"""
app/models.py
SQLAlchemy ORM models for PashuMitra.
"""
from sqlalchemy import Column, Integer, String, DateTime, Boolean, Float, Text
from sqlalchemy.sql import func
from app.database import Base


class Farmer(Base):
    __tablename__ = "farmers"

    id         = Column(Integer, primary_key=True, index=True)
    phone      = Column(String(15), unique=True, index=True, nullable=False)
    name       = Column(String(100), nullable=True)
    language   = Column(String(20), default="hindi")
    village    = Column(String(100), nullable=True)
    district   = Column(String(100), nullable=True)
    is_premium = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    def __repr__(self):
        return f"<Farmer phone={self.phone} name={self.name}>"


class QueryLog(Base):
    __tablename__ = "query_logs"

    id         = Column(Integer, primary_key=True, index=True)
    phone      = Column(String(15), index=True, nullable=False)
    query_text = Column(String(500), nullable=True)
    disease    = Column(String(200), nullable=True)
    severity   = Column(String(20), nullable=True)
    language   = Column(String(20), default="hindi")
    created_at = Column(DateTime(timezone=True), server_default=func.now())


# ── Feature: Milk Tracking ────────────────────────────────────────────────────
class Animal(Base):
    """Represents a single animal owned by a farmer."""
    __tablename__ = "animals"

    id         = Column(Integer, primary_key=True, index=True)
    phone      = Column(String(15), index=True, nullable=False)   # farmer's phone
    tag        = Column(String(50), nullable=False)                # e.g. "Laxmi", "Tag-03"
    animal_type = Column(String(30), default="cow")               # cow / buffalo / goat
    breed      = Column(String(50), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    def __repr__(self):
        return f"<Animal tag={self.tag} phone={self.phone}>"


class MilkLog(Base):
    """Daily milk yield entry for an animal."""
    __tablename__ = "milk_logs"

    id         = Column(Integer, primary_key=True, index=True)
    phone      = Column(String(15), index=True, nullable=False)
    animal_tag = Column(String(50), nullable=False)
    date       = Column(String(10), nullable=False)               # YYYY-MM-DD
    morning_l  = Column(Float, default=0.0)                       # litres
    evening_l  = Column(Float, default=0.0)
    total_l    = Column(Float, default=0.0)
    notes      = Column(String(200), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


# ── Feature: Vaccination Reminders ───────────────────────────────────────────
class VaccinationRecord(Base):
    """Tracks vaccination history and calculates next due date."""
    __tablename__ = "vaccination_records"

    id             = Column(Integer, primary_key=True, index=True)
    phone          = Column(String(15), index=True, nullable=False)
    animal_tag     = Column(String(50), nullable=False)
    vaccine_name   = Column(String(100), nullable=False)          # FMD, PPR, HS, etc.
    last_given     = Column(String(10), nullable=False)           # YYYY-MM-DD
    next_due       = Column(String(10), nullable=False)           # YYYY-MM-DD
    reminder_sent  = Column(Boolean, default=False)
    notes          = Column(String(200), nullable=True)
    created_at     = Column(DateTime(timezone=True), server_default=func.now())


# ── Feature: Vet Teleconsult Booking ─────────────────────────────────────────
class VetBooking(Base):
    """A ₹99 vet teleconsult booking."""
    __tablename__ = "vet_bookings"

    id             = Column(Integer, primary_key=True, index=True)
    phone          = Column(String(15), index=True, nullable=False)
    farmer_name    = Column(String(100), nullable=True)
    animal_tag     = Column(String(50), nullable=True)
    complaint      = Column(String(500), nullable=True)
    slot_date      = Column(String(10), nullable=False)           # YYYY-MM-DD
    slot_time      = Column(String(5), nullable=False)            # HH:MM
    amount         = Column(Integer, default=99)
    payment_status = Column(String(20), default="pending")        # pending / paid / refunded
    booking_status = Column(String(20), default="confirmed")      # confirmed / cancelled / completed
    txn_id         = Column(String(100), nullable=True)
    vet_notes      = Column(Text, nullable=True)
    created_at     = Column(DateTime(timezone=True), server_default=func.now())
