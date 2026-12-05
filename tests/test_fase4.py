"""Inferencia, escenarios, persistencia y reportes con datos y cuentas sintéticos."""
import asyncio
import base64
from contextlib import closing
from datetime import datetime
import importlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import urlencode

import joblib
import numpy as np
import pandas as pd
from itsdangerous import TimestampSigner
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import entrenar_v3 as motor
import app.database as database
from app.models_db import User, PredictionHistory, Prediction2026
from app import predictor_2026 as predictor
from app.predicciones_2026 import guardar_resultados, desde_registro
from app.runtime_config import session_secret
import activar_modelos_2026 as activador

SECRET='clave-exclusiva-de-pruebas-no-usar-en-produccion-123456'


def cookie(user_id,secret=SECRET):
    value=base64.b64encode(json.dumps({'user_id':user_id}).encode())
    return TimestampSigner(secret).sign(value).decode()


class Fase4Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=create_engine('sqlite:///:memory:',connect_args={'check_same_thread':False},poolclass=StaticPool)
        with patch.dict(os.environ,{'APPPREDICT_SESSION_SECRET':SECRET}),patch.object(database,'engine',cls.engine),patch('joblib.load',return_value=object()):
            cls.main=importlib.import_module('app.main')
        cls.main.app.user_middleware=[m for m in cls.main.app.user_middleware]
        # El secreto capturado por la app es el de este proceso de prueba.
        for m in cls.main.app.user_middleware:
            if m.cls.__name__=='SessionMiddleware':m.kwargs['secret_key']=SECRET
        cls.main.app.middleware_stack=None
        n=60
        cls.X=pd.DataFrame({'Category':['EDUCATION','TOOLS','GAME']*20,'Content Rating':['Everyone']*n,
            'Type':['Free','Paid']*30,'Price':[0.,2.]*30,'Ad_Supported':[0,1]*30,'In_App_Purchases':[1,0,1]*20},columns=predictor.FEATURES)
        cls.models={
            'regresion':motor.pipeline(DecisionTreeRegressor(max_depth=3,random_state=42),['Category','Content Rating','Type'],['Price','Ad_Supported','In_App_Purchases']).fit(cls.X,[3.6,4.2,4.6]*20),
            'clasificacion':motor.pipeline(ExtraTreesClassifier(n_estimators=5,max_depth=3,random_state=42,n_jobs=1),['Category','Content Rating','Type'],['Price','Ad_Supported','In_App_Purchases']).fit(cls.X,['Baja','Media','Alta']*20)}

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        folder=self.root/'models'/'v3_2026';folder.mkdir(parents=True)
        models={}
        for task,model in self.models.items():
            file=folder/(task+'.joblib');joblib.dump(model,file)
            core=model.named_steps['model']
            models[task]={'archivo':file.name,'sha256':predictor.sha256(file),'nombre':'Modelo sintético '+task,
                'algoritmo':type(core).__name__,'parametros':core.get_params(deep=False)}
        self.info={'schema_version':1,'perfil':'2026_usd_6_entradas','features':predictor.FEATURES,
            'versiones':predictor.versiones(),'protocolo_sha256':'protocolo-sintetico-fase4','modelos':models,
            'opciones':{'categories':['EDUCATION','TOOLS','GAME'],'content_ratings':['Everyone'],
                'types':['Free','Paid'],'price_max':49.99},
            'metricas_finales':{'regresion':{'MAE':.3,'RMSE':.5,'R2':.1},
                'clasificacion':{'Accuracy':.5,'F1_Macro':.4,'F1_Weighted':.45}}}
        self.config=folder/'activo.json';self.config.write_text(json.dumps(self.info),encoding='utf-8')
        self.patch_root=patch.object(predictor,'ROOT',self.root);self.patch_root.start();self.addCleanup(self.patch_root.stop)
        database.Base.metadata.drop_all(self.engine);database.Base.metadata.create_all(self.engine)
        self.db=sessionmaker(bind=self.engine)();self.addCleanup(self.db.close)
        self.users=[User(full_name='Cuenta A',email='a@ejemplo.test',hashed_password='sintetico'),User(full_name='Cuenta B',email='b@ejemplo.test',hashed_password='sintetico')]
        self.db.add_all(self.users);self.db.commit()
        self.main.app.dependency_overrides[database.get_db]=lambda:self.db
        self.addCleanup(self.main.app.dependency_overrides.clear)
        self.values={'app_name':'Mi app sintética','category':'EDUCATION','content_rating':'Everyone','app_type':'Free',
            'price':'0.00','ad_supported':'1','in_app_purchases':'0'}

    def http(self,path,method='GET',values=None,user=None,secret=SECRET):
        query=b''
        if '?' in path:path,query=path.split('?',1);query=query.encode()
        body=urlencode(values or {},doseq=True).encode();messages=[];received=False
        headers=[(b'content-type',b'application/x-www-form-urlencoded'),(b'content-length',str(len(body)).encode())]
        if user is not None:headers.append((b'cookie',('session='+cookie(user,secret)).encode()))
        scope={'type':'http','http_version':'1.1','method':method,'path':path,'raw_path':path.encode(),
            'query_string':query,'headers':headers,'scheme':'http','server':('test',80),'client':('127.0.0.1',123),'root_path':''}
        async def receive():
            nonlocal received
            if not received:received=True;return {'type':'http.request','body':body,'more_body':False}
            return {'type':'http.disconnect'}
        async def send(message):messages.append(message)
        asyncio.run(self.main.app(scope,receive,send))
        status=next(m['status'] for m in messages if m['type']=='http.response.start')
        content=b''.join(m.get('body',b'') for m in messages if m['type']=='http.response.body')
        return status,content

    def result(self):
        from app.predicciones_2026 import estimar
        return estimar(self.values)

    def test_entradas_invalidas_no_llegan_a_inferencia(self):
        info,models=predictor.cargar()
        for key,value in [('price','nan'),('price','inf'),('price','-1'),('price','100'),('price','2'),
                          ('category','INVENTADA'),('ad_supported','true'),('in_app_purchases',True),('app_name','x'*101)]:
            values={**self.values,key:value}
            with self.subTest(key=key,value=value),patch.object(models['regresion'],'predict',side_effect=AssertionError('No inferir')):
                with self.assertRaises(ValueError):predictor.predecir(values)

    def test_nombre_no_es_feature_y_probabilidades_respetan_clases(self):
        a=predictor.predecir(self.values);b=predictor.predecir({**self.values,'app_name':'Otro nombre'})
        self.assertEqual(a['rating'],b['rating']);self.assertEqual(a['probabilidades'],b['probabilidades'])
        self.assertEqual(list(a['probabilidades']),predictor.LABELS)
        self.assertAlmostEqual(sum(a['probabilidades'].values()),1)
        self.assertEqual(a['prob_asignada'],a['probabilidades'][a['popularidad']])

    def test_hash_y_versiones_se_validan_antes_de_cargar(self):
        path=self.config.parent/self.info['modelos']['regresion']['archivo'];path.write_bytes(b'alterado')
        with patch('joblib.load',side_effect=AssertionError('No deserializar')):
            with self.assertRaises(predictor.ModeloNoDisponible):predictor.cargar()
        with self.assertRaises(predictor.ModeloNoDisponible):predictor.verificar_versiones({'sklearn':'0.0.0'})

    def test_prediccion_autenticada_guarda_solo_seis_entradas_en_tabla_nueva(self):
        status,body=self.http('/predecir-2026','POST',self.values,self.users[0].id)
        self.assertEqual(status,200,body.decode());self.assertIn('Mi app sintética',body.decode())
        self.assertEqual(self.db.query(PredictionHistory).count(),0)
        row=self.db.query(Prediction2026).one();self.assertEqual(row.user_id,self.users[0].id)
        self.assertEqual(row.ad_supported,1);self.assertFalse(hasattr(row,'size_mb'))
        self.assertEqual(json.loads(row.model_snapshot_json)['protocolo_sha256'],self.info['protocolo_sha256'])

    def test_visitante_predice_y_exporta_sin_guardar_en_cuenta(self):
        status,body=self.http('/predecir-2026','POST',self.values)
        self.assertEqual(status,200);self.assertIn('no se guardó en una cuenta',body.decode())
        self.assertEqual(self.db.query(Prediction2026).count(),0)
        status,body=self.http('/exportar-2026','POST',{**self.values,'protocolo_sha256':self.info['protocolo_sha256']})
        self.assertEqual(status,200);self.assertTrue(body.startswith(b'%PDF'))
        self.assertEqual(self.db.query(Prediction2026).count(),0)

    def comparison_values(self):
        return {**{k+'_a':v for k,v in self.values.items()},**{k+'_b':v for k,v in self.values.items()}}

    def test_comparacion_usa_mismo_protocolo_y_guarda_ambos_escenarios(self):
        status,body=self.http('/comparar','POST',self.comparison_values(),self.users[0].id)
        self.assertEqual(status,200,body.decode());self.assertIn('+0.0000',body.decode())
        rows=self.db.query(Prediction2026).all();self.assertEqual(len(rows),2)
        self.assertEqual(rows[0].comparison_id,rows[1].comparison_id);self.assertIsNotNone(rows[0].comparison_id)
        self.assertEqual(rows[0].model_snapshot_json,rows[1].model_snapshot_json)

    def test_escenario_b_invalido_no_guarda_a(self):
        values=self.comparison_values();values['ad_supported_b']='INVALIDO'
        status,_=self.http('/comparar','POST',values,self.users[0].id)
        self.assertEqual(status,422);self.assertEqual(self.db.query(Prediction2026).count(),0)

    def test_pdf_moderno_y_comparacion_exigen_propietario_sin_repredecir(self):
        results=[self.result(),self.result()];guardar_resultados(self.db,self.users[0],results)
        rid=results[0]['registro_id'];cid=results[0]['comparison_id']
        with patch.object(predictor,'predecir',side_effect=AssertionError('No recalcular')):
            for path in [f'/descargar-reporte-2026/{rid}',f'/comparacion-reporte/{cid}']:
                for user in [None,self.users[1].id]:self.assertEqual(self.http(path,user=user)[0],404)
                status,body=self.http(path,user=self.users[0].id);self.assertEqual(status,200);self.assertTrue(body.startswith(b'%PDF'))
            self.assertEqual(self.http(f'/resultado-2026/{rid}',user=self.users[1].id)[0],404)

    def legacy(self,user,name='Histórico propio'):
        row=PredictionHistory(user_id=user,app_name=name,category='EDUCATION',genre='Education',
            content_rating='Everyone',app_type='Free',price=0,size_mb=35,min_android_ver=5,
            rating_pred=4.2,popularity_pred='Alta',confidence=64.,suggestions_json='[]',created_at=datetime(2026,12,5,4,56))
        self.db.add(row);self.db.commit();return row

    def test_historial_preserva_2018_identifica_2026_y_convierte_hora(self):
        old=self.legacy(self.users[0].id);self.legacy(self.users[1].id,'HISTORICO_AJENO')
        guardar_resultados(self.db,self.users[0],[self.result()])
        status,body=self.http('/historial',user=self.users[0].id);html=body.decode()
        self.assertEqual(status,200);self.assertIn('Histórico propio',html);self.assertIn('Mi app sintética',html)
        self.assertNotIn('HISTORICO_AJENO',html);self.assertIn('2026-12-04 23:56',html)
        status,body=self.http('/historial?perfil=2026',user=self.users[0].id)
        self.assertEqual(status,200);self.assertNotIn('Histórico propio',body.decode())
        self.assertEqual(self.db.query(PredictionHistory).filter_by(id=old.id).one().size_mb,35)

    def test_pdf_historico_protegido_y_cookie_con_clave_antigua_rechazada(self):
        row=self.legacy(self.users[0].id,'Nombre <desconocido> & acentos')
        path=f'/descargar-reporte/{row.id}'
        for user in [None,self.users[1].id]:self.assertEqual(self.http(path,user=user)[0],404)
        status,body=self.http(path,user=self.users[0].id);self.assertEqual(status,200);self.assertTrue(body.startswith(b'%PDF'))
        self.assertEqual(self.http(path,user=self.users[0].id,secret='apppredict-ai-secret-key-2026-production')[0],404)

    def test_pdf_exportado_rechaza_cambio_de_protocolo(self):
        status,_=self.http('/exportar-2026','POST',{**self.values,'protocolo_sha256':'distinto'})
        self.assertEqual(status,409)

    def test_modelo_no_disponible_no_usa_historico_silenciosamente(self):
        self.config.unlink()
        with self.assertLogs('app.predicciones_2026',level='ERROR'):
            status,body=self.http('/predecir-2026','POST',self.values)
        self.assertEqual(status,503);self.assertIn('no está disponible',body.decode())
        self.assertEqual(self.db.query(Prediction2026).count(),0)

    def test_secreto_local_persistente_y_entorno_validado(self):
        with patch.dict(os.environ,{},clear=True):
            first=session_secret(self.root);second=session_secret(self.root)
            self.assertEqual(first,second);self.assertGreaterEqual(len(first),32)
        with patch.dict(os.environ,{'APPPREDICT_SESSION_SECRET':'corta'}):
            with self.assertRaises(ValueError):session_secret(self.root)

    def test_activacion_copia_sin_sobrescribir_originales_y_respalda_sqlite(self):
        selection=self.root/'selection';selection.mkdir();final=selection/'evaluacion_final_2026';final.mkdir()
        for task,spec in self.info['modelos'].items():shutil.copy2(self.config.parent/spec['archivo'],selection/spec['archivo'])
        frozen={'protocolo':'sintetico'};digest=activador.evaluacion.huella(frozen)
        tasks={t:{'modelo':s['nombre'],'artefacto':s['archivo'],'artefacto_sha256':s['sha256'],'algoritmo':s['algoritmo'],'parametros':s['parametros']} for t,s in self.info['modelos'].items()}
        final_result={'evaluacion':'holdout_interno_final','protocolo_sha256':digest,
            'tareas':{t:{'candidato':self.info['metricas_finales'][t]} for t in tasks}}
        (final/'metricas_finales.json').write_text(json.dumps(final_result));(final/'evaluacion.json').write_text(json.dumps(
            {'estado':'completado','protocolo_sha256':digest,'candidatos_sha256':{t:s['artefacto_sha256'] for t,s in tasks.items()}}))
        original=self.root/'models'/'modelo_rating.joblib';original.write_bytes(b'original intacto')
        with closing(sqlite3.connect(self.root/'app_predict.db')) as db:
            with db:
                db.execute('CREATE TABLE legado (id INTEGER)')
                db.execute('INSERT INTO legado VALUES (7)')
        manifest={'particion':{'desarrollo':list(self.X.index)},'versiones':self.info['versiones']}
        real_connect=sqlite3.connect
        connections=[]
        fail_backup=False
        class ObservedConnection(sqlite3.Connection):
            def backup(self,target,*args,**kwargs):
                if fail_backup:
                    raise sqlite3.OperationalError('Respaldo interrumpido de prueba')
                return super().backup(target,*args,**kwargs)
        def tracked_connect(*args,**kwargs):
            connection=real_connect(*args,**kwargs,factory=ObservedConnection)
            connections.append(connection)
            return connection
        with patch.object(activador.evaluacion,'validar',return_value=(self.X,manifest,{'tareas':tasks},frozen,self.info['versiones'])), \
             patch.object(activador.evaluacion,'cargar_modelos'),patch.object(activador,'comprobar_fuentes'), \
             patch.object(self.models['regresion'],'fit',side_effect=AssertionError('No reentrenar')), \
             patch.object(activador.sqlite3,'connect',side_effect=tracked_connect):
            info,backup=activador.activar(selection,self.root/'prep',self.root/'protocol',self.root)
            self.assertEqual(len(connections),2)
            for connection in connections:
                with self.assertRaises(sqlite3.ProgrammingError):connection.execute('SELECT 1')
            # También deben cerrarse si el respaldo falla; la configuración activa se conserva.
            before=self.config.read_bytes()
            connections.clear();fail_backup=True
            with self.assertRaises(sqlite3.OperationalError):
                activador.activar(selection,self.root/'prep',self.root/'protocol',self.root)
            self.assertEqual(self.config.read_bytes(),before)
            self.assertEqual(len(connections),2)
            for connection in connections:
                with self.assertRaises(sqlite3.ProgrammingError):connection.execute('SELECT 1')
        self.assertEqual(original.read_bytes(),b'original intacto');self.assertTrue(backup.is_file())
        with closing(sqlite3.connect(backup)) as db:
            self.assertEqual(db.execute('SELECT id FROM legado').fetchone()[0],7)
        self.assertEqual(info['protocolo_sha256'],digest);self.assertTrue(predictor.cargar(self.root))


if __name__=='__main__':unittest.main()
