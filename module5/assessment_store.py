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


def save_flow(
    flow_id: str,
    cv_id: int,
    data: dict,
    session: Session | None = None,
) -> None:
    """Insert or update one assessment flow.

    With a session, nothing is committed here: the caller commits, so the
    flow can be saved together with other records in one transaction.
    """

    if session is None:
        with Session(get_engine()) as db:
            save_flow(flow_id, cv_id, data, db)
            db.commit()
        return

    record = session.get(AssessmentFlowRecord, flow_id)

    if record is None:
        session.add(
            AssessmentFlowRecord(
                flow_id=flow_id,
                cv_id=cv_id,
                data=data,
            )
        )
    else:
        record.cv_id = cv_id
        record.data = data
        record.updated_at = datetime.now(timezone.utc)


def get_latest_flow(cv_id: int) -> tuple[str, dict] | None:
    """The most recently updated flow of one CV, as (flow_id, data)."""

    with Session(get_engine()) as session:
        record = session.scalars(
            select(AssessmentFlowRecord)
            .where(AssessmentFlowRecord.cv_id == cv_id)
            .order_by(AssessmentFlowRecord.updated_at.desc())
        ).first()

        if record is None:
            return None

        return record.flow_id, dict(record.data)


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