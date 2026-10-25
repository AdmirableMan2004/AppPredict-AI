import bcrypt
from fastapi import Request


def hash_password(password: str) -> str:
    """Genera un hash seguro con bcrypt acotando la contraseña a 72 bytes max."""
    pwd_bytes = password.encode('utf-8')[:72]
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(pwd_bytes, salt).decode('utf-8')


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verifica la contraseña ingresada contra el hash almacenado."""
    pwd_bytes = plain_password.encode('utf-8')[:72]
    hashed_bytes = hashed_password.encode('utf-8')
    return bcrypt.checkpw(pwd_bytes, hashed_bytes)


def get_current_user_optional(request: Request, db):
    """Obtiene el usuario activo a partir de la cookie de sesión."""
    user_id = request.session.get("user_id")
    if not user_id:
        return None
    from app.models_db import User
    return db.query(User).filter(User.id == user_id).first()