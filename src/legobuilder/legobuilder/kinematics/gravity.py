from dataclasses import dataclass, field
import numpy as np


@dataclass
class WeightModel:
    """
    Multi-body gravity compensation model for 5-DOF robot arm with gripper as end-effector.
    """
    # Motor masses (kg) - set these to your measured values
    elbow_mass: float = 0.360 # X5-4
    wrist_tilt_mass: float = 0.330 # X5-1

    # Link masses (kg)
    lowerarm_mass: float = 0.282  # ~ 10 more grams than upperarm
    upperarm_mass: float = 0.272
    ee_mass: float = 0.12 + 0.345  # 0.15 (wrist bracket + gripper) + 0.345 (X5-1)

    # Center-of-mass distances along each link from proximal joint (m)
    lowerarm_com: float = 0.178   # midpoint of 0.3556
    upperarm_com: float = 0.152   # midpoint of 0.3048
    ee_com: float = 0.1          # effective CoM of end effector assembly

    # Link lengths from URDF (m)
    lowerarm_length: float = 0.3556
    upperarm_length: float = 0.3048
    
    joint_directions: dict[str, int] = field(default_factory=lambda: {
        'shoulder': 1,
        'elbow': -1,
        'wrist_tilt': 1
    })

    g: float = 9.81

    # Pre-computed moment coefficients
    _C1: float = field(init=False, repr=False)
    _C2: float = field(init=False, repr=False)
    _C3: float = field(init=False, repr=False)

    def __post_init__(self):
        # Compute how much mass each motor is responsible for lifting, and the corresponding torque coefficients.
        self.wrist_tilt_support = self.ee_mass
        self.elbow_support = self.upperarm_mass + self.wrist_tilt_mass + self.wrist_tilt_support + (0.3) # TODO: figure out why 0.15 is needed
        self.shoulder_support = self.lowerarm_mass + self.elbow_mass + self.elbow_support

        # Separate link's own mass (at CoM) from distal mass (at end of link)
        distal_to_shoulder = self.shoulder_support - self.lowerarm_mass
        distal_to_elbow = self.elbow_support - self.upperarm_mass

        self._C1 = self.g * (self.lowerarm_mass * self.lowerarm_com
                             + distal_to_shoulder * self.lowerarm_length)
        self._C2 = self.g * (self.upperarm_mass * self.upperarm_com
                             + distal_to_elbow * self.upperarm_length)
        self._C3 = self.g * self.wrist_tilt_support * self.ee_com

    def compute_gravity_torques(
        self, 
        q: np.ndarray,
        logger = None
    ) -> np.ndarray:
        """
        Compute gravity compensation torques for the full joint vector.

        Args:
            q: Joint angle array [base, shoulder, elbow, wrist_tilt, wrist_roll, gripper]

        Returns:
            Torque array of same length. Only shoulder, elbow, wrist_tilt are nonzero.
        """
        s_d = self.joint_directions['shoulder']
        e_d = self.joint_directions['elbow']
        w_d = self.joint_directions['wrist_tilt']
        
        s_th = s_d * q[1]
        e_th = e_d * q[2]
        w_th = w_d * q[3]
        
        # NOTE: Only care about sine because 0 angle is when robot is pointing staight up
        sin_s   = np.sin(s_th)
        sin_se  = np.sin(s_th + e_th)
        sin_sew = np.sin(s_th + e_th + w_th)

        grav_wrist    = self._C3 * sin_sew
        grav_elbow    = self._C2 * sin_se + grav_wrist
        grav_shoulder = self._C1 * sin_s + grav_elbow

        tau_shoulder = - s_d * grav_shoulder
        tau_elbow = - e_d * grav_elbow
        tau_wrist = -w_d * grav_wrist
        
        if logger is not None:
            logger.info(
                f"th3={s_th + e_th + w_th:.2f}, tau3={tau_wrist:.2f}, "
                f"th2={s_th + e_th:.2f}, tau2={tau_elbow:.2f}, "
                f"th1={s_th:.2f}, tau1={tau_shoulder:.2f}"
            )

        tau = np.zeros(len(q))
        tau[1] = tau_shoulder
        tau[2] = tau_elbow
        tau[3] = tau_wrist
        return tau
