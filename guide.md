```
ssh ubuntu@turtlebot3a

ros2 launch turtlebot3_bringup camera.launch.py 

ros2 launch turtlebot3_bringup robot.launch.py

```

```
export ROS_DOMAIN_ID = 31

 python3 waffle_pi_mujoco/run_turtlebot_travnav.py --ros-args -p ckpt:=deployment/models/6.pth  -p device:=cpu -p max_v:=0.1  -p max_w:=0.5 -p stamped:=true

python3 waffle_pi_mujoco/run_turtlebot_nomad.py --ros-args -p ckpt:=deployment/models/nomad.pth  -p context_size:=5 -p image_topic:=/camera/image_raw -p stamped:=true
```



### Notes
camera hz 

ros2 topic hz /camera/image_raw
average rate: 16.224
        min: 0.042s max: 0.089s std dev: 0.01299s window: 18
average rate: 16.564
        min: 0.040s max: 0.089s std dev: 0.01187s window: 35
^Cc5dv228ht26g12@dominion:~/Documents$ ros2 topic bw /camera/image_raw
Subscribed to [/camera/image_raw]
3.78 MB/s from 11 messages
        Message size mean: 0.31 MB min: 0.31 MB max: 0.31 MB
4.54 MB/s from 28 messages
        Message size mean: 0.31 MB min: 0.31 MB max: 0.31 MB
4.67 MB/s from 44 messages
        Message size mean: 0.31 MB min: 0.31 MB max: 0.31 MB
