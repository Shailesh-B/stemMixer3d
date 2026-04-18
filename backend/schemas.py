"""Pydantic models for validated position JSON returned by Claude."""

from pydantic import BaseModel, Field

STEM_NAMES = ("vocals", "drums", "bass", "other")


class Position(BaseModel):
    azimuth: float = Field(..., ge=-180, le=180, description="0=front, +90=right, 180=behind, -90=left")
    elevation: float = Field(0.0, ge=-40, le=90, description="0=ear level, +90=overhead")
    distance: float = Field(1.5, ge=0.5, le=10.0, description="meters from listener")


class StemPositions(BaseModel):
    vocals: Position
    drums: Position
    bass: Position
    other: Position

    def as_dict(self) -> dict[str, Position]:
        return {name: getattr(self, name) for name in STEM_NAMES}
