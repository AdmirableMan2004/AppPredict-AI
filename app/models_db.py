from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from datetime import datetime, timezone
from app.database import Base


def utc_now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(100), nullable=False)
    email = Column(String(120), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=utc_now)

    predictions = relationship("PredictionHistory", back_populates="owner")


class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    app_name = Column(String(100), nullable=False)
    category = Column(String(50), nullable=False)
    genre = Column(String(50), nullable=False)
    content_rating = Column(String(50), nullable=False)
    app_type = Column(String(10), nullable=False)
    price = Column(Float, nullable=False)
    size_mb = Column(Float, nullable=False)
    min_android_ver = Column(Float, nullable=False)
    
    # Resultados del modelo
    rating_pred = Column(Float, nullable=False)
    popularity_pred = Column(String(20), nullable=False)
    confidence = Column(Float, nullable=False)
    suggestions_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utc_now)

    owner = relationship("User", back_populates="predictions")


class Prediction2026(Base):
    __tablename__ = "predictions_2026"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    app_name = Column(String(100), nullable=False)
    category = Column(String(80), nullable=False)
    content_rating = Column(String(50), nullable=False)
    app_type = Column(String(10), nullable=False)
    price = Column(Float, nullable=False)
    ad_supported = Column(Integer, nullable=False)
    in_app_purchases = Column(Integer, nullable=False)
    rating_pred = Column(Float, nullable=False)
    rating_raw = Column(Float, nullable=False)
    popularity_pred = Column(String(20), nullable=False)
    confidence = Column(Float, nullable=False)
    probabilities_json = Column(Text, nullable=False)
    suggestions_json = Column(Text, nullable=False)
    model_snapshot_json = Column(Text, nullable=False)
    comparison_id = Column(String(36), nullable=True, index=True)
    created_at = Column(DateTime, default=utc_now)
