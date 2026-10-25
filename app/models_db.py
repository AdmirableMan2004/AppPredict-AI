from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from datetime import datetime
from app.database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(100), nullable=False)
    email = Column(String(120), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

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
    created_at = Column(DateTime, default=datetime.utcnow)

    owner = relationship("User", back_populates="predictions")