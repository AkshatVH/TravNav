```
ssh ubuntu@turtlebot3a

ros2 launch turtlebot3_bringup camera.launch.py 

ros2 launch turtlebot3_bringup robot.launch.py

```

```
export ROS_DOMAIN_ID = 31

python3 waffle_pi_mujoco/run_turtlebot.py --ros-args -p ckpt:=deployment/models/6.pth  -p device:=cpu -p max_v:=0.1 -p max_w:=0.3 -p stamped:=true

```