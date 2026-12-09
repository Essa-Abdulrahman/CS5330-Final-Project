
bl_info = {
    "name": "Facial Mocap Control Center",
    "author": "Facial Mocap Project",
    "version": (1, 0, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > Face Mocap",
    "description": "Live facial motion capture control panel",
    "category": "Animation"
}

import bpy
import socket
import json
import time
import os

from bpy.props import (
    StringProperty,
    BoolProperty,
    FloatProperty
)


# ==========================================
# CONFIGURATION
# ==========================================

CONTROL_IP = "127.0.0.1"
CONTROL_PORT = 9011

CHANNELS = [
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",

    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",

    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",

    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",

    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",

    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut"
]


GROUPS = {
    "Eyebrows": [
        "browDownLeft",
        "browDownRight",
        "browInnerUp",
        "browOuterUpLeft",
        "browOuterUpRight"
    ],

    "Eyes": [
        "eyeBlinkLeft",
        "eyeBlinkRight",
        "eyeLookDownLeft",
        "eyeLookDownRight",
        "eyeLookInLeft",
        "eyeLookInRight",
        "eyeLookOutLeft",
        "eyeLookOutRight",
        "eyeLookUpLeft",
        "eyeLookUpRight",
        "eyeSquintLeft",
        "eyeSquintRight",
        "eyeWideLeft",
        "eyeWideRight"
    ],

    "Cheeks and Nose": [
        "cheekPuff",
        "cheekSquintLeft",
        "cheekSquintRight",
        "noseSneerLeft",
        "noseSneerRight"
    ],

    "Jaw": [
        "jawForward",
        "jawLeft",
        "jawOpen",
        "jawRight"
    ],

    "Mouth": [
        name for name in CHANNELS
        if name.startswith("mouth")
    ],

    "Tongue": [
        "tongueOut"
    ]
}


# ==========================================
# PROPERTY INITIALIZATION
# ==========================================

def initialize_properties(scene):

    for name in CHANNELS:

        value_key = "mocap_" + name

        enabled_key = "mocap_enabled_" + name

        if value_key not in scene:

            scene[value_key] = 0.0

        if enabled_key not in scene:

            scene[enabled_key] = True


# ==========================================
# SHARED RUNTIME
# ==========================================

def runtime():

    return bpy.app.driver_namespace.get(
        "facial_mocap",
        {}
    )


def send_capture_command(command):

    message = json.dumps({
        "command": command
    }).encode("utf-8")

    sock = socket.socket(
        socket.AF_INET,
        socket.SOCK_DGRAM
    )

    try:

        sock.sendto(
            message,
            (CONTROL_IP, CONTROL_PORT)
        )

    finally:

        sock.close()


# ==========================================
# CALIBRATION OPERATOR
# ==========================================

class MOCAP_OT_calibrate(bpy.types.Operator):

    bl_idname = "mocap.calibrate"

    bl_label = "Calibrate Neutral Face"

    bl_description = "Recalculate neutral facial position"

    def execute(self, context):

        try:

            send_capture_command("calibrate")

            self.report(
                {"INFO"},
                "Calibration requested"
            )

        except OSError as error:

            self.report(
                {"ERROR"},
                str(error)
            )

        return {"FINISHED"}


# ==========================================
# RECORDING OPERATORS
# ==========================================

class MOCAP_OT_record_start(bpy.types.Operator):

    bl_idname = "mocap.record_start"

    bl_label = "Start Recording"

    def execute(self, context):

        callback = runtime().get("start")

        if callback:

            callback()

            return {"FINISHED"}

        self.report(
            {"ERROR"},
            "Facial receiver is not running"
        )

        return {"CANCELLED"}


class MOCAP_OT_record_stop(bpy.types.Operator):

    bl_idname = "mocap.record_stop"

    bl_label = "Stop Recording"

    def execute(self, context):

        callback = runtime().get("stop")

        if callback:

            callback()

            return {"FINISHED"}

        return {"CANCELLED"}


# ==========================================
# PLAYBACK OPERATOR
# ==========================================

class MOCAP_OT_playback(bpy.types.Operator):

    bl_idname = "mocap.playback"

    bl_label = "Play / Pause"

    def execute(self, context):

        if context.screen:

            bpy.ops.screen.animation_play()

        return {"FINISHED"}


# ==========================================
# SAVE OPERATOR
# ==========================================

class MOCAP_OT_save(bpy.types.Operator):

    bl_idname = "mocap.save"

    bl_label = "Save Blender Project"

    def execute(self, context):

        try:

            bpy.ops.wm.save_mainfile()

            self.report(
                {"INFO"},
                "Project saved"
            )

        except Exception as error:

            self.report(
                {"ERROR"},
                str(error)
            )

            return {"CANCELLED"}

        return {"FINISHED"}


# ==========================================
# EXPORT ANIMATION
# ==========================================

class MOCAP_OT_export_fbx(bpy.types.Operator):

    bl_idname = "mocap.export_fbx"

    bl_label = "Export Animation FBX"

    bl_description = (
        "Export selected character mesh and armature "
        "with baked animation"
    )

    def execute(self, context):

        scene = context.scene

        filepath = bpy.path.abspath(
            scene.mocap_export_path
        )

        if not filepath.lower().endswith(".fbx"):

            filepath += ".fbx"

        if not context.selected_objects:

            self.report(
                {"ERROR"},
                "Select the character mesh and armature first"
            )

            return {"CANCELLED"}

        try:

            bpy.ops.export_scene.fbx(
                filepath=filepath,
                use_selection=True,
                bake_anim=True,
                bake_anim_use_all_actions=False,
                add_leaf_bones=False,
                path_mode="AUTO"
            )

            self.report(
                {"INFO"},
                "FBX export completed"
            )

        except Exception as error:

            self.report(
                {"ERROR"},
                "Export failed: " + str(error)
            )

            return {"CANCELLED"}

        return {"FINISHED"}


# ==========================================
# CHANNEL RESET
# ==========================================

class MOCAP_OT_reset_channels(bpy.types.Operator):

    bl_idname = "mocap.reset_channels"

    bl_label = "Reset Facial Channels"

    def execute(self, context):

        scene = context.scene

        for name in CHANNELS:

            scene["mocap_" + name] = 0.0

        return {"FINISHED"}


# ==========================================
# MAIN PANEL
# ==========================================

class VIEW3D_PT_facial_mocap(bpy.types.Panel):

    bl_label = "Facial Mocap Control Center"

    bl_idname = "VIEW3D_PT_facial_mocap"

    bl_space_type = "VIEW_3D"

    bl_region_type = "UI"

    bl_category = "Face Mocap"

    def draw(self, context):

        layout = self.layout

        scene = context.scene

        initialize_properties(scene)

        state = runtime()

        # ----------------------------------
        # CONNECTION STATUS
        # ----------------------------------

        box = layout.box()

        box.label(
            text="TRACKING STATUS",
            icon="CAMERA_DATA"
        )

        last_packet = scene.get(
            "face_last_packet",
            0.0
        )

        connected = (
            last_packet > 0
            and time.time() - last_packet < 0.5
        )

        detected = (
            connected
            and scene.get("face_detected", False)
        )

        if detected:

            box.label(
                text="FACE DETECTED",
                icon="CHECKMARK"
            )

        elif connected:

            box.label(
                text="NO FACE DETECTED",
                icon="ERROR"
            )

        else:

            box.label(
                text="DISCONNECTED",
                icon="CANCEL"
            )

        box.label(
            text="Sequence: " + str(
                scene.get("face_sequence", 0)
            )
        )

        # ----------------------------------
        # CALIBRATION
        # ----------------------------------

        box = layout.box()

        box.label(
            text="NEUTRAL CALIBRATION",
            icon="ORIENTATION_GLOBAL"
        )

        calibrated = scene.get(
            "face_calibrated",
            False
        )

        box.label(
            text=(
                "Calibrated"
                if calibrated
                else "Waiting for calibration"
            ),
            icon=(
                "CHECKMARK"
                if calibrated
                else "TIME"
            )
        )

        box.operator(
            "mocap.calibrate",
            icon="RECOVER_LAST"
        )

        # ----------------------------------
        # FACIAL CHANNELS
        # ----------------------------------

        box = layout.box()

        box.label(
            text="52 FACIAL BLENDSHAPES",
            icon="SHAPEKEY_DATA"
        )

        enabled_count = sum(
            bool(scene.get(
                "mocap_enabled_" + name,
                True
            ))
            for name in CHANNELS
        )

        box.label(
            text=f"{enabled_count} / 52 channels enabled"
        )

        box.operator(
            "mocap.reset_channels",
            icon="LOOP_BACK"
        )

        # Individual channel groups.
        for group_name, names in GROUPS.items():

            group = box.box()

            group.label(
                text=group_name,
                icon="DOWNARROW_HLT"
            )

            for name in names:

                row = group.row(align=True)

                value_key = "mocap_" + name

                enabled_key = (
                    "mocap_enabled_" + name
                )

                row.prop(
                    scene,
                    f'["{value_key}"]',
                    text=name,
                    slider=True
                )

                row.prop(
                    scene,
                    f'["{enabled_key}"]',
                    text=""
                )

        # ----------------------------------
        # RECORDING
        # ----------------------------------

        box = layout.box()

        box.label(
            text="ANIMATION RECORDING",
            icon="REC"
        )

        recorder = state.get("recorder")

        is_recording = (
            recorder.recording
            if recorder
            else False
        )

        if is_recording:

            box.label(
                text="RECORDING",
                icon="REC"
            )

        else:

            box.label(
                text="STANDBY",
                icon="PAUSE"
            )

        row = box.row(align=True)

        row.operator(
            "mocap.record_start",
            text="Record",
            icon="REC"
        )

        row.operator(
            "mocap.record_stop",
            text="Stop",
            icon="SNAP_FACE"
        )

        box.separator()

        # ----------------------------------
        # TIMELINE
        # ----------------------------------

        box.label(
            text="TIMELINE",
            icon="TIME"
        )

        row = box.row()

        row.label(
            text=f"Current: {scene.frame_current}"
        )

        row.label(
            text=f"End: {scene.frame_end}"
        )

        row = box.row()

        row.operator(
            "mocap.playback",
            text="Play / Pause",
            icon="PLAY"
        )

        # ----------------------------------
        # SAVE / EXPORT
        # ----------------------------------

        box = layout.box()

        box.label(
            text="SAVE AND EXPORT",
            icon="EXPORT"
        )

        box.operator(
            "mocap.save",
            text="Save Blender Project",
            icon="FILE_TICK"
        )

        box.prop(
            scene,
            "mocap_export_path",
            text="FBX Path"
        )

        box.operator(
            "mocap.export_fbx",
            text="Export Character Animation",
            icon="EXPORT"
        )


# ==========================================
# REGISTRATION
# ==========================================

CLASSES = (
    MOCAP_OT_calibrate,
    MOCAP_OT_record_start,
    MOCAP_OT_record_stop,
    MOCAP_OT_playback,
    MOCAP_OT_save,
    MOCAP_OT_export_fbx,
    MOCAP_OT_reset_channels,
    VIEW3D_PT_facial_mocap
)


def register():

    for cls in CLASSES:

        try:

            bpy.utils.register_class(cls)

        except ValueError:

            bpy.utils.unregister_class(cls)

            bpy.utils.register_class(cls)

    bpy.types.Scene.mocap_export_path = StringProperty(
        name="Export Path",
        description="Destination for character FBX",
        subtype="FILE_PATH",
        default="//facial_animation.fbx"
    )

    for scene in bpy.data.scenes:

        initialize_properties(scene)

    print("FACIAL MOCAP CONTROL PANEL REGISTERED")


def unregister():

    if hasattr(
        bpy.types.Scene,
        "mocap_export_path"
    ):

        del bpy.types.Scene.mocap_export_path

    for cls in reversed(CLASSES):

        try:

            bpy.utils.unregister_class(cls)

        except RuntimeError:
            pass

    print("FACIAL MOCAP PANEL UNREGISTERED")


if __name__ == "__main__":

    register()
