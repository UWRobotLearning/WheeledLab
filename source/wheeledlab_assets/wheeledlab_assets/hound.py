from isaaclab.actuators import ImplicitActuatorCfg, DCMotorCfg

# Isaac Lab 2.x raised the solver's effort limit to this value for explicit actuators and for implicit ones without a
# limit. Isaac Lab 3.1 keeps the limit stored in the asset instead, so it is set here to keep the same behavior.
SOLVER_EFFORT_LIMIT = 1.0e9

## HOUND actuator config
HOUND_ACTUATOR_CFG = {
    "steering_joints": ImplicitActuatorCfg(
        joint_names_expr= ["front_left_wheel_steer", "front_right_wheel_steer"],
        actuator_velocity_limit=10.0,
        joint_velocity_limit=10.0,
        actuator_effort_limit=3.2,
        joint_effort_limit=3.2,
        stiffness=100.0,
        damping=10.,
        friction=0.,
    ),
    "throttle_joints": DCMotorCfg(
        joint_names_expr=[".*throttle"],
        saturation_effort=1.05,
        actuator_effort_limit=0.25,
        actuator_velocity_limit=450.,
        joint_effort_limit=SOLVER_EFFORT_LIMIT,
        stiffness=0,
        damping=1000.,
        friction=0.0,
    ),
}

HOUND_SUS_ACTUATOR_CFG = { # 4WD
    **HOUND_ACTUATOR_CFG,
    "suspension": ImplicitActuatorCfg(
        joint_names_expr=[".*_suspension"],
        joint_effort_limit=SOLVER_EFFORT_LIMIT, # Passive joint
        stiffness=1e8,
        damping=0.,
        friction=.5,
    ),
}

## HOUND 2WD Configuration with suspension
HOUND_SUS_2WD_ACTUATOR_CFG = {
    "steering_joints": HOUND_SUS_ACTUATOR_CFG["steering_joints"],
    "suspension": HOUND_SUS_ACTUATOR_CFG["suspension"],
    "throttle_joints": HOUND_SUS_ACTUATOR_CFG["throttle_joints"].replace(
        joint_names_expr=["back_.*throttle"],
        actuator_effort_limit=0.5, # More torque for two wheel drive
    ),
    "passive_joints": ImplicitActuatorCfg(
        joint_names_expr=["front_.*throttle"],
        joint_effort_limit=SOLVER_EFFORT_LIMIT,
        stiffness=0.0,
        damping=0.0,
        friction=0.0,
    ),
}
