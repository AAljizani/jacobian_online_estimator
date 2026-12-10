# Source this in every terminal for the demo, from the repo folder:
#   cd ~/jacobian_online_estimator && source demo_env.sh
# The real arm runs on the default ROS domain, and LOCALHOST keeps the nodes from finding
# other ROS computers on the room's network.
source /opt/ros/jazzy/setup.bash
source install/setup.bash
unset ROS_DOMAIN_ID
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
