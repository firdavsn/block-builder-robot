from dataclasses import dataclass, field
import numpy as np


@dataclass
class WeightModel:
    """
    Multi-body gravity compensation model for 5-DOF robot arm with gripper as end-effector.

    Arm Diagram (zero position = straight up)
    ==========================================

             ⊗ ee (m_ee)
             |←d_ee→(CoM)
      wrist  ●  [M_w at joint]
             |
             |←d₂→(CoM)
             |  L₂
      elbow  ●  [M_e at joint]
             |
             |←d₁→(CoM)
             |  L₁
    shoulder ●
             |
            ═══ base


    Variables
    ---------
    Symbol    Code field          Meaning
    ------    ----------          -------
    m₁        lowerarm_mass       lowerarm link mass
    m₂        upperarm_mass       upperarm link mass
    m_ee      ee_mass             end-effector assembly mass
    M_e       elbow_mass          elbow motor mass (sits at elbow joint)
    M_w       wrist_tilt_mass     wrist motor mass (sits at wrist joint)
    L₁        lowerarm_length     lowerarm length
    L₂        upperarm_length     upperarm length
    d₁        lowerarm_com        lowerarm CoM distance from shoulder
    d₂        upperarm_com        upperarm CoM distance from elbow
    d_ee      ee_com              ee CoM distance from wrist
    θ₁        s_th                shoulder absolute angle from vertical
    θ₁₂       s_th + e_th         upperarm absolute angle from vertical
    θ₁₂₃      s_th + e_th + w_th  ee absolute angle from vertical


    Derivation
    ----------
    Each joint must support everything distal to it.

    Effective supported masses (accumulate tip → base):

        W₃ = m_ee
        W₂ = m₂ + M_w + W₃
        W₁ = m₁ + M_e + W₂

    Each link produces two moment terms about its proximal joint:
      1. Link's own mass at its CoM:   m·g·d_com·sin(θ_abs)
      2. All distal mass at link tip:  W_distal·g·L·sin(θ_abs)

    Precomputed coefficients:

        C₁ = g·(m₁·d₁  + (W₁ - m₁)·L₁)     ← shoulder
        C₂ = g·(m₂·d₂  + (W₂ - m₂)·L₂)     ← elbow
        C₃ = g·W₃·d_ee                     ← wrist

    Torques (accumulate wrist → shoulder):

        τ_w = C₃·sin(θ₁₂₃)
        τ_e = C₂·sin(θ₁₂)  + τ_w
        τ_s = C₁·sin(θ₁)   + τ_e

    Motor command negates gravity torque:  τ_motor = -dir · τ_gravity
    """
    # Motor masses (kg) - set these to your measured values
    elbow_mass: float = 0.360 # X5-4
    wrist_tilt_mass: float = 0.330 # X5-1

    # Link masses (kg)
    lowerarm_mass: float = 0.282  # ~ 10 more grams than upperarm
    upperarm_mass: float = 0.272
    ee_mass: float = 0.12 + 0.345 + 0.12 # 0.15 (wrist bracket + gripper) + 0.345 (X5-1) + 0.15 (depth cam)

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
        self.elbow_support = self.upperarm_mass + self.wrist_tilt_mass + self.wrist_tilt_support + (0.2) # TODO: figure out why 0.15 is needed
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
