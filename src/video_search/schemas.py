# models.py
from dataclasses import dataclass

@dataclass
class FrameCapture:
    timestamp: float
    frame_path: str
    
    @classmethod
    def from_dict(cls, data: dict) -> "FrameCapture":
        return cls(
            timestamp=float(data["timestamp"]),
            frame_path=data["frame_path"]
        )

@dataclass
class SceneCapture:
    timestamp: float
    frame_path: str
    text: str
    
    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "frame_path": self.frame_path,
            "text": self.text
        }

def format_timestamp(seconds: float) -> str:
    """Convert seconds to HH:MM:SS format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"