"""Camera source abstraction.

v1 (POC): the browser webcam via getUserMedia. The frontend captures
downscaled frames periodically and posts them to /api/expression; the
server never opens a camera itself. See frontend/src/App.jsx.

Later: a server-side source (e.g. an RTSP camera, or the Z-IOT camera via
a local receiver) can implement the same contract — yield JPEG frame bytes
at a modest rate — and feed detector.detect() + TriggerTracker exactly
like the browser path does. Nothing else in the app needs to change.
"""


class BrowserWebcamSource:
    """Marker for the v1 source: frames arrive over HTTP from the browser."""

    kind = "browser-webcam"


class RtspCameraSource:
    """Stub for a future server-side RTSP source. Not implemented in v1."""

    kind = "rtsp"

    def __init__(self, url):
        self.url = url

    def frames(self):
        raise NotImplementedError(
            "Server-side RTSP capture is planned after the webcam POC; "
            "see README 'Camera sources'."
        )
