import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from PIL import Image
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image as ImageMsg

from travnav_policy import TravNavPolicy

MAX_V = 0.2
MAX_W = 0.6
RATE = 4
EPS = 1e-8
STALE_SECONDS = 1.0
INSET_SIZE = 160
INSET_PPM = 80

CHANNELS = {'bgr8': 3, 'rgb8': 3, 'bgra8': 4, 'rgba8': 4, 'mono8': 1}
CONVERT = {
    'bgr8': cv2.COLOR_BGR2RGB,
    'bgra8': cv2.COLOR_BGRA2RGB,
    'rgba8': cv2.COLOR_RGBA2RGB,
    'mono8': cv2.COLOR_GRAY2RGB,
}
GREEN = (0, 255, 0)
RED = (255, 0, 0)


def to_rgb(msg):
    c = CHANNELS[msg.encoding]
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    img = buf.reshape(msg.height, msg.step)[:, :msg.width * c]
    img = img.reshape(msg.height, msg.width, c)
    if msg.encoding in CONVERT:
        img = cv2.cvtColor(img, CONVERT[msg.encoding])
    return np.ascontiguousarray(img)


def trav_panel(frame, trav):
    from matplotlib import cm

    h, w = frame.shape[:2]
    m = Image.fromarray((np.clip(trav, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    m = np.asarray(m).astype(np.float32) / 255.0
    color = (cm.viridis(m)[..., :3] * 255).astype(np.uint8)
    blend = (0.5 * frame + 0.5 * color).astype(np.uint8)
    return np.concatenate([frame, color, blend], axis=1)


def pd_controller(waypoint, max_v, max_w):
    dx, dy = float(waypoint[0]), float(waypoint[1])
    dt = 1.0 / RATE
    if abs(dx) < EPS and abs(dy) < EPS:
        v, w = 0.0, 0.0
    elif abs(dx) < EPS:
        v, w = 0.0, np.sign(dy) * np.pi / (2 * dt)
    else:
        v, w = dx / dt, np.arctan(dy / dx) / dt
    return float(np.clip(v, 0.0, max_v)), float(np.clip(w, -max_w, max_w))


def project(points, width, height, cam_height, hfov_deg):
    f = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    out = []
    for x, y in points:
        if x < 0.05:
            out.append(None)
            continue
        out.append((int(width / 2.0 - f * y / x), int(height / 2.0 + f * cam_height / x)))
    return out


def draw_overlay(frame, points, index, cam_height, hfov_deg):
    img = frame.copy()
    h, w = img.shape[:2]
    prev = None
    for i, p in enumerate(project(points, w, h, cam_height, hfov_deg)):
        if p is None or not (0 <= p[0] < w and 0 <= p[1] < h):
            prev = None
            continue
        if prev is not None:
            cv2.line(img, prev, p, GREEN, 2)
        cv2.circle(img, p, 7 if i == index else 4, RED if i == index else GREEN, -1)
        prev = p

    inset = np.full((INSET_SIZE, INSET_SIZE, 3), 30, dtype=np.uint8)
    base = (INSET_SIZE // 2, INSET_SIZE - 1)
    cv2.circle(inset, base, 4, (255, 255, 255), -1)
    prev = base
    for i, (x, y) in enumerate(points):
        p = (int(base[0] - y * INSET_PPM), int(base[1] - x * INSET_PPM))
        if not (0 <= p[0] < INSET_SIZE and 0 <= p[1] < INSET_SIZE):
            break
        cv2.line(inset, prev, p, GREEN, 1)
        cv2.circle(inset, p, 4 if i == index else 2, RED if i == index else GREEN, -1)
        prev = p
    region = img[:INSET_SIZE, :INSET_SIZE]
    img[:INSET_SIZE, :INSET_SIZE] = cv2.addWeighted(region, 0.3, inset, 0.7, 0)
    return img


class TravNavNode(Node):
    def __init__(self):
        super().__init__('travnav_node')
        self.declare_parameter('ckpt', '')
        self.declare_parameter('device', 'cpu')
        self.declare_parameter('goal', '')
        self.declare_parameter('use_trav', True)
        self.declare_parameter('waypoint', 2)
        self.declare_parameter('stamped', False)
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('cmd_topic', '/cmd_vel')
        self.declare_parameter('trav_out', '')
        self.declare_parameter('max_v', MAX_V)
        self.declare_parameter('max_w', MAX_W)
        self.declare_parameter('overlay', True)
        self.declare_parameter('overlay_topic', '/travnav/overlay')
        self.declare_parameter('show', False)
        self.declare_parameter('cam_height', 0.12)
        self.declare_parameter('hfov', 62.2)

        p = lambda name: self.get_parameter(name).value
        ckpt = p('ckpt')
        if not ckpt:
            raise RuntimeError('Set the ckpt parameter: -p ckpt:=/path/to/model.pth')

        # self.waypoint_index = int(p('waypoint'))
        self.waypoint_index = 6
        self.stamped = bool(p('stamped'))
        self.trav_out = p('trav_out')
        self.max_v = float(p('max_v'))
        self.max_w = float(p('max_w'))
        self.overlay_on = bool(p('overlay'))
        self.show = bool(p('show'))
        self.cam_height = float(p('cam_height'))
        self.hfov = float(p('hfov'))
        self.scale = MAX_V / RATE
        self.frame = None
        self.frame_time = 0.0
        self.writer = None

        self.policy = TravNavPolicy(
            ckpt,
            device=p('device'),
            context_size=5,
            num_samples=1,
            use_trav=bool(p('use_trav')),
        )
        if p('goal'):
            self.policy.set_goal(np.array(Image.open(p('goal')).convert('RGB')))

        self.create_subscription(
            ImageMsg, p('image_topic'), self.on_image, qos_profile_sensor_data
        )
        msg_type = TwistStamped if self.stamped else Twist
        self.pub = self.create_publisher(msg_type, p('cmd_topic'), 10)
        self.overlay_pub = self.create_publisher(ImageMsg, p('overlay_topic'), 1)
        self.timer = self.create_timer(1.0 / RATE, self.control_loop)
        self.get_logger().info('travnav_node ready')

    def on_image(self, msg):
        try:
            self.frame = to_rgb(msg)
            self.frame_time = time.monotonic()
        except KeyError:
            self.get_logger().error(f'Unsupported encoding: {msg.encoding}')

    def publish(self, v, w):
        if self.stamped:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.twist.linear.x = v
            msg.twist.angular.z = w
        else:
            msg = Twist()
            msg.linear.x = v
            msg.angular.z = w
        self.pub.publish(msg)

    def publish_overlay(self, img):
        msg = ImageMsg()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera'
        msg.height, msg.width = img.shape[:2]
        msg.encoding = 'rgb8'
        msg.step = msg.width * 3
        msg.data = img.tobytes()
        self.overlay_pub.publish(msg)

    def write_trav(self, frame):
        trav = self.policy.last_trav_map
        if not self.trav_out or trav is None:
            return
        panel = trav_panel(frame, trav)
        if self.writer is None:
            h, w = panel.shape[:2]
            self.writer = cv2.VideoWriter(
                self.trav_out, cv2.VideoWriter_fourcc(*'mp4v'), RATE, (w, h)
            )
        self.writer.write(cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    def control_loop(self):
        frame = self.frame
        if frame is None or time.monotonic() - self.frame_time > STALE_SECONDS:
            self.publish(0.0, 0.0)
            self.get_logger().warn('No fresh camera frame. Robot stopped.')
            return

        start = time.perf_counter()
        try:
            self.policy.push(frame)
            actions = self.policy.infer()
        except Exception as e:
            self.publish(0.0, 0.0)
            self.get_logger().error(f'Inference failed: {e}')
            return

        points = actions[0] * self.scale
        waypoint = points[self.waypoint_index].copy()
        v, w = pd_controller(waypoint, self.max_v, self.max_w)
        self.publish(v, w)

        if self.overlay_on or self.show:
            img = draw_overlay(frame, points, self.waypoint_index, self.cam_height, self.hfov)
            if self.overlay_on:
                self.publish_overlay(img)
            if self.show:
                cv2.imshow('travnav', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                cv2.waitKey(1)
        self.write_trav(frame)

        elapsed = time.perf_counter() - start
        self.get_logger().info(f'v={v:.3f} w={w:.3f} infer={elapsed * 1000:.0f} ms')
        if elapsed > 1.0 / RATE:
            self.get_logger().warn('infer() is slower than the 250 ms budget.')

    def close(self):
        for _ in range(3):
            try:
                self.publish(0.0, 0.0)
            except Exception:
                break
            time.sleep(0.05)
        if self.writer is not None:
            self.writer.release()
        if self.show:
            cv2.destroyAllWindows()


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = TravNavNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()