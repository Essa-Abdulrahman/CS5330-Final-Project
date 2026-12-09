
import bpy
import json


class FacialRig:
    """Drives the face mesh shape keys from capture packets.

    Expression only: head pose is not used (head-mounted camera).
    """

    def __init__(self, mapping_path):

        with open(
            mapping_path,
            "r",
            encoding="utf-8"
        ) as f:

            self.config = json.load(f)

        objects = self.config["objects"]

        self.face = bpy.data.objects.get(
            objects["face"]
        )

        # The capture side already smooths; stacking filters flattens
        # fast motions like a quick mouth open/close. 1.0 = no smoothing.
        self.face_alpha = self.config.get(
            "smoothing", {}
        ).get("face_alpha", 1.0)

        self.smoothed = {}

        self._validate()

    # ======================================
    # VALIDATION
    # ======================================

    def _validate(self):

        if not self.face:

            print("WARNING: Face object not found.")

        elif not self.face.data.shape_keys:

            print("WARNING: Face has no shape keys.")

    # ======================================
    # SMOOTHING
    # ======================================

    def smooth(self, name, value, alpha=None):

        value = float(value)

        if alpha is None:
            alpha = self.face_alpha

        if name not in self.smoothed:

            self.smoothed[name] = value

        else:

            previous = self.smoothed[name]

            self.smoothed[name] = (
                previous
                + alpha * (
                    value - previous
                )
            )

        return self.smoothed[name]

    # ======================================
    # FACIAL SHAPE KEYS
    # ======================================

    def update_face(self, blendshapes):

        facial_config = self.config["facial"]

        if not facial_config["enabled"]:
            return

        if not self.face:
            return

        if not self.face.data.shape_keys:
            return

        key_blocks = (
            self.face.data.shape_keys.key_blocks
        )

        mappings = facial_config["shape_keys"]

        default_multiplier = facial_config[
            "default_multiplier"
        ]

        for source_name, target_name in mappings.items():

            # Individual channel enable/disable.
            enabled = bpy.context.scene.get(
                "mocap_enabled_" + source_name,
                True
            )

            if not enabled:

                if target_name in key_blocks:

                    key_blocks[target_name].value = 0.0

                self.smoothed.pop(
                    "shape_" + target_name,
                    None
                )

                continue

            if source_name not in blendshapes:
                continue

            if target_name not in key_blocks:
                continue

            value = float(
                blendshapes[source_name]
            )

            value *= default_multiplier

            value = max(
                0.0,
                min(1.0, value)
            )

            key_blocks[target_name].value = self.smooth(
                "shape_" + target_name,
                value
            )

    # ======================================
    # COMPLETE UPDATE
    # ======================================

    def update(self, packet):

        if not packet.get("faceDetected", False):

            self.reset()

            return

        self.update_face(
            packet.get("blendshapes", {})
        )

    # ======================================
    # RESET
    # ======================================

    def reset(self):

        if self.face and self.face.data.shape_keys:

            for key in (
                self.face.data.shape_keys.key_blocks
            ):

                if key.name != "Basis":

                    key.value = 0.0

        self.smoothed.clear()
