from fastapi import FastAPI, Request, Form, Depends, status, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import func
from pathlib import Path
import joblib
import json
import numpy as np
import pandas as pd

from fastapi.responses import Response
from app.pdf_generator import generar_pdf_analisis

from app.database import engine, get_db, Base
from app.models_db import User, PredictionHistory, Prediction2026
from app.auth import hash_password, verify_password, get_current_user_optional
from app.recommender import generar_sugerencias
from app.paneles import crear_router
from app.predicciones_2026 import crear_router as crear_router_predictivo
from app.historial_unificado import registros_usuario
from app.predictor_2026 import disponible as perfil_2026_disponible
from app.runtime_config import session_secret

# Crear las tablas en la base de datos SQLite si no existen
Base.metadata.create_all(bind=engine)

# Rutas base
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
MODELS_DIR = PROJECT_DIR / "models"

app = FastAPI(title="AppPredict AI", version="3.0.0-dev")

# Clave secreta para gestión de sesiones con cookies
app.add_middleware(SessionMiddleware, secret_key=session_secret())

# Archivos estáticos y Jinja2
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app.include_router(crear_router(templates))
app.include_router(crear_router_predictivo(templates))

# Cargar artefactos de Machine Learning
modelo_rating = joblib.load(MODELS_DIR / "modelo_rating.joblib")
modelo_popularidad = joblib.load(MODELS_DIR / "modelo_popularidad.joblib")

with open(MODELS_DIR / "opciones_formulario.json", "r", encoding="utf-8") as f:
    opciones = json.load(f)


# --- RUTAS DE NAVEGACIÓN Y VISTAS ---

@app.get("/", response_class=HTMLResponse)
async def home(request: Request, db: Session = Depends(get_db)):
    user = get_current_user_optional(request, db)
    total, promedio, recientes = None, None, []
    modern = perfil_2026_disponible()
    if user:
        total = sum(db.query(func.count(model.id)).filter(model.user_id == user.id).scalar()
                    for model in [PredictionHistory, Prediction2026])
        model = Prediction2026 if modern else PredictionHistory
        promedio = db.query(func.avg(model.rating_pred)).filter(model.user_id == user.id).scalar()
        recientes = registros_usuario(db, user.id, limit=4)
    return templates.TemplateResponse(
        request=request, name="index.html",
        context={"user": user, "total": total, "promedio": promedio, "recientes": recientes,
                 "perfil_principal": "2026" if modern else "2018"}
    )


# Mapeos de traducción para la interfaz de usuario (UI en Español -> Modelo en Inglés)
MAP_CATEGORIAS = {
    "ART_AND_DESIGN": "Arte y Diseño",
    "AUTO_AND_VEHICLES": "Autos y Vehículos",
    "BEAUTY": "Belleza",
    "BOOKS_AND_REFERENCE": "Libros y Referencia",
    "BUSINESS": "Negocios",
    "COMICS": "Cómics",
    "COMMUNICATION": "Comunicación",
    "DATING": "Citas y Pareja",
    "EDUCATION": "Educación",
    "ENTERTAINMENT": "Entretenimiento",
    "EVENTS": "Eventos",
    "FAMILY": "Familia y Niños",
    "FINANCE": "Finanzas",
    "FOOD_AND_DRINK": "Comida y Bebida",
    "GAME": "Juegos",
    "HEALTH_AND_FITNESS": "Salud y Ejercicio",
    "HOUSE_AND_HOME": "Hogar y Vivienda",
    "LIBRARIES_AND_DEMO": "Bibliotecas y Demos",
    "LIFESTYLE": "Estilo de Vida",
    "MAPS_AND_NAVIGATION": "Mapas y Navegación",
    "MEDICAL": "Medicina",
    "NEWS_AND_MAGAZINES": "Noticias y Revistas",
    "PARENTING": "Maternidad y Crianza",
    "PERSONALIZATION": "Personalización",
    "PHOTOGRAPHY": "Fotografía",
    "PRODUCTIVITY": "Productividad",
    "SHOPPING": "Compras",
    "SOCIAL": "Redes Sociales",
    "SPORTS": "Deportes",
    "TOOLS": "Herramientas",
    "TRAVEL_AND_LOCAL": "Viajes y Turismo",
    "VIDEO_PLAYERS": "Reproductores de Video",
    "WEATHER": "Clima y Tiempo"
}

MAP_CONTENT_RATING = {
    "Everyone": "Para Todos (Everyone)",
    "Everyone 10+": "Para Todos (+10 años)",
    "Teen": "Adolescentes (Teen)",
    "Mature 17+": "Adultos (+17 años)",
    "Adults only 18+": "Sólo Adultos (+18 años)",
    "Unrated": "Sin Clasificar"
}


# Mapeo de términos individuales para Géneros Específicos
MAP_GENEROS_TERMINOS = {
    "Action": "Acción",
    "Action & Adventure": "Acción y Aventura",
    "Adventure": "Aventura",
    "Arcade": "Arcade / Recreativos",
    "Art & Design": "Arte y Diseño",
    "Auto & Vehicles": "Autos y Vehículos",
    "Beauty": "Belleza",
    "Board": "Juegos de Mesa",
    "Books & Reference": "Libros y Referencia",
    "Brain Games": "Juegos de Ingenio / Mente",
    "Business": "Negocios",
    "Card": "Juegos de Cartas",
    "Casino": "Casino",
    "Casual": "Casual",
    "Comics": "Cómics",
    "Communication": "Comunicación",
    "Creativity": "Creatividad",
    "Dating": "Citas y Pareja",
    "Education": "Educación",
    "Educational": "Educativo",
    "Entertainment": "Entretenimiento",
    "Events": "Eventos",
    "Finance": "Finanzas",
    "Food & Drink": "Comida y Bebida",
    "Health & Fitness": "Salud y Ejercicio",
    "House & Home": "Hogar y Vivienda",
    "Libraries & Demo": "Bibliotecas y Demos",
    "Lifestyle": "Estilo de Vida",
    "Maps & Navigation": "Mapas y Navegación",
    "Medical": "Medicina",
    "Music": "Música",
    "Music & Audio": "Música y Audio",
    "News & Magazines": "Noticias y Revistas",
    "Parenting": "Maternidad y Crianza",
    "Personalization": "Personalización",
    "Photography": "Fotografía",
    "Productivity": "Productividad",
    "Puzzle": "Puzles / Rompecabezas",
    "Racing": "Carreras",
    "Role Playing": "Juegos de Rol (RPG)",
    "Shopping": "Compras",
    "Simulation": "Simulación",
    "Social": "Redes Sociales",
    "Sports": "Deportes",
    "Strategy": "Estrategia",
    "Tools": "Herramientas",
    "Travel & Local": "Viajes y Turismo",
    "Trivia": "Trivia / Preguntas",
    "Video Players & Editors": "Reproductores y Editores de Video",
    "Weather": "Clima",
    "Word": "Juegos de Palabras",
    "Pretend Play": "Juegos de Rol Infantil"
}


def traducir_genero(genero_raw: str) -> str:
    """Traduce géneros simples y compuestos (ej. 'Board;Brain Games' -> 'Juegos de Mesa / Juegos de Ingenio')"""
    partes = genero_raw.split(";")
    partes_traducidas = [MAP_GENEROS_TERMINOS.get(p.strip(), p.strip()) for p in partes]
    return " / ".join(partes_traducidas)

@app.get("/analizar", response_class=HTMLResponse)
async def formulario_analisis(request: Request, db: Session = Depends(get_db)):
    user = get_current_user_optional(request, db)
    
    categories_mapped = [
        (cat, MAP_CATEGORIAS.get(cat, cat.replace("_", " ").title())) 
        for cat in opciones["categories"]
    ]
    content_ratings_mapped = [
        (cr, MAP_CONTENT_RATING.get(cr, cr)) 
        for cr in opciones["content_ratings"]
    ]
    
    # Traducción dinámica de géneros simples y compuestos
    genres_mapped = [
        (g, traducir_genero(g)) 
        for g in opciones["genres"]
    ]

    return templates.TemplateResponse(
        request=request,
        name="analizar.html",
        context={
            "user": user,
            "categories": categories_mapped,
            "genres": genres_mapped,
            "content_ratings": content_ratings_mapped,
            "types": opciones["types"]
        }
    )


@app.post("/predecir", response_class=HTMLResponse)
async def procesar_prediccion(
    request: Request,
    app_name: str = Form(...),
    category: str = Form(...),
    genre: str = Form(...),
    content_rating: str = Form(...),
    app_type: str = Form(...),
    price: float = Form(0.0),
    size_mb: float = Form(...),
    min_android_ver: float = Form(...),
    db: Session = Depends(get_db)
):
    user = get_current_user_optional(request, db)

    if app_type == "Free":
        price = 0.0

    # DataFrame estandarizado para inferencia
    input_data = pd.DataFrame([{
        "Category": category,
        "Genres": genre,
        "Content Rating": content_rating,
        "Type": app_type,
        "Price": price,
        "Size_MB": size_mb,
        "Min_Android_Ver": min_android_ver
    }])

    # 1. Inferencia Modelo Regresión (Rating)
    rating_pred = float(np.clip(modelo_rating.predict(input_data)[0], 1.0, 5.0))

    # 2. Inferencia Modelo Clasificación (Popularidad)
    popularidad_pred = str(modelo_popularidad.predict(input_data)[0])
    probabilidades = modelo_popularidad.predict_proba(input_data)[0]
    clases_modelo = list(modelo_popularidad.classes_)
    confianza = float(np.max(probabilidades) * 100)
    
    prob_dict = {clase: round(float(prob) * 100, 2) for clase, prob in zip(clases_modelo, probabilidades)}

    # 3. Generación de Sugerencias Prescriptivas (Motor de IA)
    sugerencias = generar_sugerencias(category, app_type, price, size_mb, min_android_ver)

    # 4. Guardar registro en la Base de Datos SQLite
    nueva_prediccion = PredictionHistory(
        user_id=user.id if user else None,
        app_name=app_name,
        category=category,
        genre=genre,
        content_rating=content_rating,
        app_type=app_type,
        price=price,
        size_mb=size_mb,
        min_android_ver=min_android_ver,
        rating_pred=round(rating_pred, 2),
        popularity_pred=popularidad_pred,
        confidence=round(confianza, 1),
        suggestions_json=json.dumps(sugerencias, ensure_ascii=False)
    )
    db.add(nueva_prediccion)
    db.commit()
    db.refresh(nueva_prediccion)

    return templates.TemplateResponse(
        request=request,
        name="resultado.html",
        context={
            "user": user,
            "prediction_id": nueva_prediccion.id if user else None,
            "app_name": app_name,
            "category": category,
            "genre": genre,
            "content_rating": content_rating,
            "app_type": app_type,
            "price": price,
            "size_mb": size_mb,
            "min_android_ver": min_android_ver,
            "rating_estimado": round(rating_pred, 2),
            "popularidad": popularidad_pred,
            "confianza": round(confianza, 1),
            "probabilidades": prob_dict,
            "sugerencias": sugerencias
        }
    )


@app.get("/historial", response_class=HTMLResponse)
async def ver_historial(request: Request, db: Session = Depends(get_db)):
    user = get_current_user_optional(request, db)
    
    # Si no hay usuario autenticado, redirigir a Login
    if not user:
        return RedirectResponse(
            url="/login?msg=Debes+iniciar+sesion+para+consultar+tu+historial", 
            status_code=status.HTTP_302_FOUND
        )

    perfil = request.query_params.get("perfil", "todos")
    if perfil not in ["todos", "2018", "2026"]:
        raise HTTPException(status_code=422, detail="Perfil de historial no válido.")
    registros = registros_usuario(db, user.id)
    if perfil != "todos":
        registros = [row for row in registros if row.perfil == perfil]
    return templates.TemplateResponse(
        request=request, name="historial.html",
        context={"user": user, "registros": registros, "perfil_seleccion": perfil}
    )

@app.get("/descargar-reporte/{prediction_id}")
async def descargar_pdf(request: Request, prediction_id: int, db: Session = Depends(get_db)):
    user = get_current_user_optional(request, db)
    if not user:
        raise HTTPException(status_code=404, detail="Evaluación no encontrada")
    prediccion = db.query(PredictionHistory).filter(
        PredictionHistory.id == prediction_id, PredictionHistory.user_id == user.id).first()
    if not prediccion:
        raise HTTPException(status_code=404, detail="Evaluación no encontrada")
    return Response(content=generar_pdf_analisis(prediccion), media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="Reporte_2018_{prediccion.id}.pdf"',
                 "Cache-Control": "private, no-store"})

# --- RUTAS DE AUTENTICACIÓN ---

@app.get("/login", response_class=HTMLResponse)
async def login_form(request: Request):
    return templates.TemplateResponse(request=request, name="login.html", context={"error": None})


@app.post("/login", response_class=HTMLResponse)
async def procesar_login(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db)
):
    user = db.query(User).filter(User.email == email.strip().lower()).first()
    if not user or not verify_password(password, user.hashed_password):
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={"error": "Credenciales incorrectas. Verifica tu correo o contraseña."}
        )
    
    request.session["user_id"] = user.id
    return RedirectResponse(url="/analizar-2026" if perfil_2026_disponible() else "/analizar", status_code=status.HTTP_302_FOUND)


@app.post("/registro", response_class=HTMLResponse)
async def procesar_registro(
    request: Request,
    full_name: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db)
):
    email_clean = email.strip().lower()
    user_exists = db.query(User).filter(User.email == email_clean).first()
    if user_exists:
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={"error": "El correo ya se encuentra registrado. Inicia sesión directamente."}
        )
    
    nuevo_usuario = User(
        full_name=full_name.strip(),
        email=email_clean,
        hashed_password=hash_password(password)
    )
    db.add(nuevo_usuario)
    db.commit()
    db.refresh(nuevo_usuario)

    request.session["user_id"] = nuevo_usuario.id
    return RedirectResponse(url="/analizar-2026" if perfil_2026_disponible() else "/analizar", status_code=status.HTTP_302_FOUND)


@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/", status_code=status.HTTP_302_FOUND)
