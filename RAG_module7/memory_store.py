from datetime import datetime, timezone
from sqlalchemy import DateTime, Integer, String, JSON, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, Session
from module1.database import Base, get_engine
from RAG_module7.schemas import UserMemory, MemoryEvent
from module6.schemas import Roadmap

JSON_TYPE = JSON().with_variant(JSONB, "postgresql")


class UserMemoryRecord(Base):
    __tablename__ = "user_memories"

    cv_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    data: Mapped[dict] = mapped_column(JSON_TYPE, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


class MemoryEventRecord(Base):
    __tablename__ = "memory_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    cv_id: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    event_type: Mapped[str] = mapped_column(String(50), nullable=False)
    details: Mapped[dict] = mapped_column(JSON_TYPE, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


class RoadmapRecord(Base):
    __tablename__ = "roadmaps"

    id: Mapped[int] = mapped_column(primary_key=True)
    cv_id: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    data: Mapped[dict] = mapped_column(JSON_TYPE, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    

def save_memory(
    memory: UserMemory,
    session: Session | None = None,
) -> None:
    if session is not None:
        record = session.get(UserMemoryRecord, memory.cv_id)

        if record is None:
            session.add(
                UserMemoryRecord(
                    cv_id=memory.cv_id,
                    data=memory.model_dump(mode="json"),
                    updated_at=memory.updated_at,
                )
            )
        else:
            record.data = memory.model_dump(mode="json")
            record.updated_at = memory.updated_at

        return

    with Session(get_engine()) as db_session:
        save_memory(memory, db_session)
        db_session.commit()


def add_memory_event(
    event: MemoryEvent,
    session: Session | None = None,
) -> None:
    record = MemoryEventRecord(
        cv_id=event.cv_id,
        event_type=event.event_type,
        details=event.details,
        created_at=event.created_at,
    )

    if session is not None:
        session.add(record)
        return

    with Session(get_engine()) as db_session:
        db_session.add(record)
        db_session.commit()


def get_memory(cv_id: int) -> UserMemory | None:
    with Session(get_engine()) as session:
        record = session.get(UserMemoryRecord, cv_id)

        if record is None:
            return None

        return UserMemory.model_validate(record.data)


def get_memory_history(cv_id: int) -> list[MemoryEvent]:
    with Session(get_engine()) as session:
        records = session.scalars(
            select(MemoryEventRecord)
            .where(MemoryEventRecord.cv_id == cv_id)
            .order_by(
                    MemoryEventRecord.created_at,
                    MemoryEventRecord.id,
                )
        ).all()

        return [
            MemoryEvent(
                cv_id=record.cv_id,
                event_type=record.event_type,
                details=record.details,
                created_at=record.created_at,
            )
            for record in records
        ]


def save_roadmap(
    roadmap: Roadmap,
    session: Session | None = None,
) -> None:
    if roadmap.cv_id is None:
        raise ValueError("Roadmap must have a cv_id.")

    if session is None:
        with Session(get_engine()) as db_session:
            save_roadmap(roadmap, db_session)
            db_session.commit()
        return

    latest_version = session.scalar(
        select(RoadmapRecord.version)
        .where(RoadmapRecord.cv_id == roadmap.cv_id)
        .order_by(RoadmapRecord.version.desc())
        .limit(1)
    )

    new_version = (latest_version or 0) + 1
    roadmap.version = new_version

    session.add(
        RoadmapRecord(
            cv_id=roadmap.cv_id,
            version=new_version,
            data=roadmap.model_dump(mode="json"),
            created_at=datetime.now(timezone.utc),
        )
    )


def update_latest_roadmap(
    roadmap: Roadmap,
    session: Session | None = None,
) -> None:
    if roadmap.cv_id is None:
        raise ValueError("Roadmap must have a cv_id.")

    if session is not None:
        record = session.scalars(
            select(RoadmapRecord)
            .where(RoadmapRecord.cv_id == roadmap.cv_id)
            .order_by(
                RoadmapRecord.version.desc(),
                RoadmapRecord.created_at.desc(),
            )
        ).first()

        if record is None:
            raise ValueError("No roadmap found for this CV.")

        roadmap.version = record.version
        record.data = roadmap.model_dump(mode="json")
        return

    with Session(get_engine()) as db_session:
        update_latest_roadmap(roadmap, db_session)
        db_session.commit()
        

def get_latest_roadmap(cv_id: int) -> Roadmap | None:
    with Session(get_engine()) as session:
        record = session.scalars(
            select(RoadmapRecord)
            .where(RoadmapRecord.cv_id == cv_id)
            .order_by(
                RoadmapRecord.version.desc(),
                RoadmapRecord.created_at.desc(),
            )
        ).first()

        if record is None:
            return None

        return Roadmap.model_validate(record.data)