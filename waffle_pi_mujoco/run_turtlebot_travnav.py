import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Odometry
from PIL import Image
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CompressedImage
from sensor_msgs.msg import Image as ImageMsg

from travnav_policy import TravNavPolicy

MAX_V = 0.2
MAX_W = 0.6
RATE = 4
EPS = 1e-8
STALE_SECONDS = 1.0
MIN_FORWARD = 0.02
INSET_SIZE = 160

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


def to_robot_frame(points, pose0, pose):
    x0, y0, yaw0 = pose0
    x, y, yaw = pose
    c0, s0 = np.cos(yaw0), np.sin(yaw0)
    wx = x0 + c0 * points[:, 0] - s0 * points[:, 1]
    wy = y0 + s0 * points[:, 0] + c0 * points[:, 1]
    dx, dy = wx - x, wy - y
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * dx + s * dy, -s * dx + c * dy], axis=1)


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

    size = min(INSET_SIZE, h // 2, w // 2)
    ppm = size / 2.0
    inset = np.full((size, size, 3), 30, dtype=np.uint8)
    base = (size // 2, size - 1)
    cv2.circle(inset, base, 4, (255, 255, 255), -1)
    prev = base
    for i, (x, y) in enumerate(points):
        p = (int(base[0] - y * ppm), int(base[1] - x * ppm))
        if not (0 <= p[0] < size and 0 <= p[1] < size):
            break
        cv2.line(inset, prev, p, GREEN, 1)
        cv2.circle(inset, p, 4 if i == index else 2, RED if i == index else GREEN, -1)
        prev = p
    region = img[:size, :size]
    img[:size, :size] = cv2.addWeighted(region, 0.3, inset, 0.7, 0)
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
        self.declare_parameter('compressed', False)
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('infer_every', 1)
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
        self.waypoint_index = 1
        self.stamped = bool(p('stamped'))
        self.trav_out = p('trav_out')
        self.max_v = float(p('max_v'))
        self.max_w = float(p('max_w'))
        self.infer_every = max(1, int(p('infer_every')))
        self.overlay_on = bool(p('overlay'))
        self.show = bool(p('show'))
        self.cam_height = float(p('cam_height'))
        self.hfov = float(p('hfov'))
        self.scale = MAX_V / RATE
        self.frame = None
        self.frame_time = 0.0
        self.writer = None
        self.pose = None
        self.plan = None
        self.plan_pose = None
        self.plan_age = 0
        self.warned_odom = False

        self.policy = TravNavPolicy(
            ckpt,
            device=p('device'),
            context_size=5,
            num_samples=1,
            use_trav=bool(p('use_trav')),
        )
        if p('goal'):
            self.policy.set_goal(np.array(Image.open(p('goal')).convert('RGB')))

        if p('compressed'):
            self.create_subscription(
                CompressedImage, p('image_topic') + '/compressed',
                self.on_compressed, qos_profile_sensor_data
            )
        else:
            self.create_subscription(
                ImageMsg, p('image_topic'), self.on_image, qos_profile_sensor_data
            )
        self.create_subscription(
            Odometry, p('odom_topic'), self.on_odom, qos_profile_sensor_data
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

    def on_compressed(self, msg):
        bgr = cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            self.get_logger().error('Could not decode compressed image.')
            return
        self.frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.frame_time = time.monotonic()

    def on_odom(self, msg):
        q = msg.pose.pose.orientation
        yaw = np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, float(yaw))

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

        if self.infer_every > 1 and self.pose is None and not self.warned_odom:
            self.get_logger().warn('No odometry yet. The node infers at every step.')
            self.warned_odom = True

        start = time.perf_counter()
        try:
            self.policy.push(frame)
        except Exception as e:
            self.publish(0.0, 0.0)
            self.get_logger().error(f'Push failed: {e}')
            return

        points = None
        index = self.waypoint_index
        mode = 'follow'
        if (
            self.plan is not None
            and self.plan_pose is not None
            and self.pose is not None
            and self.plan_age < self.infer_every
        ):
            rel = to_robot_frame(self.plan, self.plan_pose, self.pose)
            index = min(self.waypoint_index + self.plan_age, len(rel) - 1)
            if rel[index][0] >= MIN_FORWARD:
                points = rel

        if points is None:
            mode = 'infer'
            try:
                actions = self.policy.infer()
            except Exception as e:
                self.publish(0.0, 0.0)
                self.get_logger().error(f'Inference failed: {e}')
                return
            points = actions[0] * self.scale
            index = self.waypoint_index
            self.plan = points.copy()
            self.plan_pose = self.pose
            self.plan_age = 0
        self.plan_age += 1

        v, w = pd_controller(points[index].copy(), self.max_v, self.max_w)
        self.publish(v, w)

        if self.overlay_on or self.show:
            img = draw_overlay(frame, points, index, self.cam_height, self.hfov)
            if self.overlay_on:
                self.publish_overlay(img)
            if self.show:
                cv2.imshow('travnav', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                cv2.waitKey(1)
        if mode == 'infer':
            self.write_trav(frame)

        elapsed = time.perf_counter() - start
        self.get_logger().info(f'{mode} v={v:.3f} w={w:.3f} t={elapsed * 1000:.0f} ms')
        if elapsed > 1.0 / RATE:
            self.get_logger().warn('One step is slower than the 250 ms budget.')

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