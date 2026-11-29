from ._base_task import Base_Task
from .utils import *
import sapien
import math
from ._GLOBAL_CONFIGS import *
from copy import deepcopy


class move_stapler_pad(Base_Task):

    def _get_success_checks(self):
        stapler_pose = self.stapler.get_pose().p
        stapler_qpose = np.abs(self.stapler.get_pose().q)
        target_pos = self.pad.get_pose().p
        eps = np.array([0.02, 0.02, 0.01])
        pos_delta = np.abs(stapler_pose - target_pos)
        orientation_spread = stapler_qpose.max() - stapler_qpose.min()

        return {
            "position_ok": bool(np.all(pos_delta < eps)),
            "position_delta": pos_delta.tolist(),
            "position_eps": eps.tolist(),
            "orientation_ok": bool(orientation_spread < 0.02),
            "orientation_spread": float(orientation_spread),
            "orientation_threshold": 0.02,
            "left_gripper_open": bool(self.robot.is_left_gripper_open()),
            "right_gripper_open": bool(self.robot.is_right_gripper_open()),
        }

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=[-0.25, 0.25],
            ylim=[-0.2, 0.0],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=True,
            rotate_lim=[0, 3.14, 0],
        )
        while abs(rand_pos.p[0]) < 0.05:
            rand_pos = rand_pose(
                xlim=[-0.25, 0.25],
                ylim=[-0.2, 0.0],
                qpos=[0.5, 0.5, 0.5, 0.5],
                rotate_rand=True,
                rotate_lim=[0, 3.14, 0],
            )
        self.stapler_id = np.random.choice([0, 1, 2, 3, 4, 5, 6], 1)[0]
        self.stapler = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="048_stapler",
            convex=True,
            model_id=self.stapler_id,
        )

        if rand_pos.p[0] > 0:
            xlim = [0.05, 0.25]
        else:
            xlim = [-0.25, -0.05]
        target_rand_pose = rand_pose(
            xlim=xlim,
            ylim=[-0.2, 0.0],
            qpos=[1, 0, 0, 0],
            rotate_rand=False,
        )
        while (np.sqrt((target_rand_pose.p[0] - rand_pos.p[0])**2 + (target_rand_pose.p[1] - rand_pos.p[1])**2) < 0.1):
            target_rand_pose = rand_pose(
                xlim=xlim,
                ylim=[-0.2, 0.0],
                qpos=[1, 0, 0, 0],
                rotate_rand=False,
            )
        half_size = [0.055, 0.03, 0.0005]

        colors = {
            "Red": (1, 0, 0),
            "Green": (0, 1, 0),
            "Blue": (0, 0, 1),
            "Yellow": (1, 1, 0),
            "Cyan": (0, 1, 1),
            "Magenta": (1, 0, 1),
            "Black": (0, 0, 0),
            "Gray": (0.5, 0.5, 0.5),
        }

        color_items = list(colors.items())
        color_index = np.random.choice(len(color_items))
        self.color_name, self.color_value = color_items[color_index]

        self.pad = create_box(
            scene=self.scene,
            pose=target_rand_pose,
            half_size=half_size,
            color=self.color_value,
            name="box",
        )
        self.add_prohibit_area(self.stapler, padding=0.1)
        self.add_prohibit_area(self.pad, padding=0.15)

        # Create target pose by combining target position with default quaternion orientation
        self.pad_pose = self.pad.get_pose().p.tolist() + [0.707, 0, 0, 0.707]

    def play_once(self):
        # Determine which arm to use based on stapler's position (right if on positive x, left otherwise)
        arm_tag = ArmTag("right" if self.stapler.get_pose().p[0] > 0 else "left")

        # Grasp the stapler with specified arm
        self.move(self.grasp_actor(self.stapler, arm_tag=arm_tag, pre_grasp_dis=0.1))
        # Move the arm upward by 0.1 meters along z-axis
        self.move(self.move_by_displacement(arm_tag, z=0.1, move_axis="arm"))

        # Place the stapler at target pose with alignment constraint
        self.move(
            self.place_actor(
                self.stapler,
                target_pose=self.pad_pose,
                arm_tag=arm_tag,
                pre_dis=0.1,
                dis=0.0,
                constrain="align",
            ))

        self.info["info"] = {
            "{A}": f"048_stapler/base{self.stapler_id}",
            "{B}": self.color_name,
            "{a}": str(arm_tag),
        }
        return self.info

    def check_success(self):
        checks = self._get_success_checks()
        return (
            checks["position_ok"]
            and checks["orientation_ok"]
            and checks["left_gripper_open"]
            and checks["right_gripper_open"]
        )

    def get_failure_reasons(self):
        checks = self._get_success_checks()
        reasons = []

        if not checks["position_ok"]:
            reasons.append(
                "position mismatch: "
                f"abs(stapler-pad)={checks['position_delta']}, tol={checks['position_eps']}"
            )
        if not checks["orientation_ok"]:
            reasons.append(
                "orientation mismatch: "
                f"spread={checks['orientation_spread']:.4f}, "
                f"threshold<{checks['orientation_threshold']:.4f}"
            )
        if not checks["left_gripper_open"]:
            reasons.append("left gripper is not open")
        if not checks["right_gripper_open"]:
            reasons.append("right gripper is not open")

        return reasons
