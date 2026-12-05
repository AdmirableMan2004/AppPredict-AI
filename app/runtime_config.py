"""Secreto local de sesión persistente, separado del código y del repositorio."""
import os
from pathlib import Path
import secrets

ROOT=Path(__file__).resolve().parents[1]


def session_secret(root=None):
    value=os.environ.get('APPPREDICT_SESSION_SECRET')
    if value is not None:
        if len(value)<32:raise ValueError('APPPREDICT_SESSION_SECRET debe tener al menos 32 caracteres.')
        return value
    path=(Path(root) if root is not None else ROOT)/'.apppredict_session_secret'
    if not path.exists():
        try:
            fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(fd,'w',encoding='utf-8') as handle:handle.write(secrets.token_urlsafe(64))
        except FileExistsError:
            pass
    value=path.read_text(encoding='utf-8').strip()
    if len(value)<32:raise ValueError('El secreto de sesión local no es válido.')
    return value
