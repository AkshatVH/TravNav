import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image

TOPIC = '/travnav/overlay'
OUT = 'nomad_recording.mp4'
FPS = 2.0


class Recorder(Node):
    def __init__(self):
        super().__init__('overlay_recorder')
        self.writer = None
        self.count = 0
        self.create_subscription(Image, TOPIC, self.on_image, 10)
        self.get_logger().info(f'Recording to {OUT}. Press Ctrl+C to stop.')

    def on_image(self, msg):
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        img = buf.reshape(msg.height, msg.step)[:, :msg.width * 3]
        img = img.reshape(msg.height, msg.width, 3)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if self.writer is None:
            self.writer = cv2.VideoWriter(
                OUT, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (msg.width, msg.height)
            )
        self.writer.write(bgr)
        self.count += 1

    def close(self):
        if self.writer is not None:
            self.writer.release()
        self.get_logger().info(f'Saved {self.count} frames to {OUT}.')


def main():
    rclpy.init()
    node = Recorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        # node.close()
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()