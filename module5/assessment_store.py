"""Persistent storage for assessment flows."""

from datetime import datetime, timezone

from sqlalchemy import DateTime, Integer, JSON, String, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, Session, mapped_column

from module1.database import Base, get_engine


JSON_TYPE = JSON().with_variant(JSONB, "postgresql")


class AssessmentFlowRecord(Base):
    __tablename__ = "assessment_flows"

    flow_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    cv_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    data: Mapped[dict] = mapped_column(JSON_TYPE, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


def save_flow(flow_id: str, cv_id: int, data: dict) -> None:
    """Insert or update one assessment flow."""

    with Session(get_engine()) as db:
        record = db.get(AssessmentFlowRecord, flow_id)

        if record is None:
            record = AssessmentFlowRecord(
                flow_id=flow_id,
                cv_id=cv_id,
                data=data,
            )
            db.add(record)
        else:
            record.cv_id = cv_id
            record.data = data
            record.updated_at = datetime.now(timezone.utc)

        db.commit()


def get_flow_data(flow_id: str) -> dict | None:
    """Retrieve the stored data for one assessment flow."""

    with Session(get_engine()) as db:
        record = db.get(AssessmentFlowRecord, flow_id)

        if record is None:
            return None

        return record.data


def delete_flow(flow_id: str) -> bool:
    """Delete one assessment flow."""

    with Session(get_engine()) as db:
        record = db.get(AssessmentFlowRecord, flow_id)

        if record is None:
            return False

        db.delete(record)
        db.commit()
        return True
