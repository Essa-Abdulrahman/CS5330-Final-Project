
import bpy
import time


class FacialAnimationRecorder:

    def __init__(self, fps=30, start_frame=1):

        self.fps = fps

        self.start_frame = start_frame

        self.recording = False

        self.start_time = 0.0

        self.last_frame = -1

        self.face_object = None

    def configure(self, face_object):

        self.face_object = face_object

    def start(self):

        if self.recording:
            return

        self.recording = True

        self.start_time = time.monotonic()

        self.last_frame = -1

        scene = bpy.context.scene

        self.start_frame = scene.frame_current

        print("FACIAL RECORDING STARTED")

    def stop(self):

        self.recording = False

        print("FACIAL RECORDING STOPPED")

    def get_frame(self):

        elapsed = (
            time.monotonic() - self.start_time
        )

        return (
            self.start_frame
            + round(elapsed * self.fps)
        )

    def record(self):

        if not self.recording:
            return

        if not self.face_object:
            return

        frame = self.get_frame()

        if frame == self.last_frame:
            return

        self.last_frame = frame

        scene = bpy.context.scene

        # ----------------------------------
        # SHAPE KEY RECORDING
        # ----------------------------------

        if self.face_object.data.shape_keys:

            keys = (
                self.face_object
                .data
                .shape_keys
                .key_blocks
            )

            for key in keys:

                if key.name == "Basis":
                    continue

                key.keyframe_insert(
                    data_path="value",
                    frame=frame
                )

        # ----------------------------------
        # SCENE TIMELINE
        # ----------------------------------

        scene.frame_end = max(
            scene.frame_end,
            frame
        )

    def toggle(self):

        if self.recording:
            self.stop()

        else:
            self.start()
