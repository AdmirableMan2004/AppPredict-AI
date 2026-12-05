"""Pruebas de paneles, privacidad e integración; todos los registros son sintéticos."""
import asyncio
import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from starlette.requests import Request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generar_paneles_2026 as generator
import entrenar_2026 as runner
import app.database as database
from app.models_db import User, PredictionHistory
from preparar_2026 import FEATURES_2026


def request(path='/', user_id=None):
    return Request({'type':'http','path':path,'method':'GET','scheme':'http','server':('test',80),
        'headers':[],'query_string':b'', 'session':{'user_id':user_id} if user_id else {},
        'router': APP.router, 'app':APP})


class LegacyRating:
    def predict(self, X):
        assert X.columns.tolist() == ['Category','Genres','Content Rating','Type','Price','Size_MB','Min_Android_Ver']
        return np.array([4.2])


class LegacyClassifier:
    classes_ = np.array(['Alta','Baja','Media'])
    def predict(self, X): return np.array(['Media'])
    def predict_proba(self, X): return np.array([[.2,.3,.5]])


APP = None


class PanelesV3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global APP
        cls.engine = create_engine('sqlite:///:memory:')
        with patch.dict('os.environ',{'APPPREDICT_SESSION_SECRET':'sesion-de-pruebas-sinteticas-1234567890'}), patch.object(database,'engine',cls.engine), patch('joblib.load',side_effect=[LegacyRating(),LegacyClassifier()]):
            cls.main = importlib.import_module('app.main')
        APP = cls.main.app
        cls.paneles = importlib.import_module('app.paneles')

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name);self.prep=self.base/'prep';self.sel=self.base/'selection'
        self.prep.mkdir();self.sel.mkdir();self.final=self.sel/'evaluacion_final_2026';self.final.mkdir()
        n=120
        frame=pd.DataFrame({'App_ID':[f'paquete.app{i}' for i in range(n)],'App':['App sintética']*n,
            'Category':['EDUCATION','TOOLS','GAME']*40,'Content Rating':['Everyone']*n,
            'Type':['Free']*n,'Price':[0.]*n,'Ad_Supported':[0,1]*60,'In_App_Purchases':[1,0,1]*40,
            'Rating':[2.4,4.5,4.8,np.nan]*30,'Installs':[1000,10000,1000000]*40,
            'Popularity_Class':['Baja','Media','Alta']*40})
        frame.to_csv(self.prep/'apps_preparadas.csv',index=False)
        prep={'estado':'preparado_sin_entrenar','perfil':'2026_usd_6_entradas','features':FEATURES_2026,
            'fuentes_sha256':{'apps.csv':'sintetico'},'auditoria':{'apps_usd':n,'rating_valido_usd':90}}
        generator.guardar(prep,self.prep/'preparacion.json')
        self.df,_,data_sha=runner.cargar_preparacion(self.prep);dev,test=runner.reservar_particion(self.df)
        self.dev,self.test=dev,test
        tasks={};stats={};matrix=None
        for task in ['regresion','clasificacion']:
            _,y=runner.datos_tarea(self.df,test,task)
            name=task+'.joblib';(self.sel/name).write_bytes(b'artefacto sintetico; nunca deserializar')
            tasks[task]={'modelo':'Candidato sintético '+task,'artefacto':name,'artefacto_sha256':generator.sha256(self.sel/name)}
            if task=='regresion':
                pred=np.full(len(y),4.3)
                rows=pd.DataFrame({'App_ID':y.index,'real':y.to_numpy(),'predicha':pred,'predicha_original':pred})
                measured=generator.metricas_regresion(y,pred)
                yd=runner.datos_tarea(self.df,dev,task)[1]
                refs={name:generator.metricas_regresion(y,np.full(len(y),constant)) for name,constant in [('mean',yd.mean()),('median',yd.median())]}
                groups=pd.cut(rows.real,[.999,3,4,5],labels=['1 a 3','mayor de 3 hasta 4','mayor de 4 hasta 5'])
                rows.assign(tramo=groups,error=abs(rows.real-rows.predicha)).groupby('tramo',observed=False).agg(apps=('real','size'),rating_real_medio=('real','mean'),rating_predicho_medio=('predicha','mean'),MAE=('error','mean')).to_csv(self.final/'rating_por_tramos.csv')
                extra={'MAE_CV':measured['MAE'],'MAE_SD':0.,'RMSE_CV':measured['RMSE'],'R2_CV':measured['R2']}
            else:
                pred=np.repeat('Alta',len(y));p=np.tile([.2,.3,.5],(len(y),1))
                rows=pd.DataFrame({'App_ID':y.index,'real':y.to_numpy(),'predicha':pred,
                    **{'prob_'+label:p[:,i] for i,label in enumerate(generator.LABELS)}})
                measured=generator.metricas_clasificacion(y,pred,p)
                yd=runner.datos_tarea(self.df,dev,task)[1];prior=yd.value_counts(normalize=True).reindex(generator.LABELS).to_numpy()
                refs={'prior':generator.metricas_clasificacion(y,np.repeat(generator.LABELS[int(prior.argmax())],len(y)),np.tile(prior,(len(y),1)))}
                report=generator.classification_report(y,pred,labels=generator.LABELS,output_dict=True,zero_division=0)
                pd.DataFrame(report).T.to_csv(self.final/'reporte_clasificacion.csv')
                bins=pd.cut(p.max(axis=1),np.linspace(0,1,11),include_lowest=True)
                rows.assign(intervalo=bins,prob_max=p.max(axis=1),acierto=rows.real.eq(rows.predicha)).groupby('intervalo',observed=False).agg(apps=('real','size'),probabilidad_media=('prob_max','mean'),frecuencia_acierto=('acierto','mean')).to_csv(self.final/'probabilidades_por_intervalos.csv')
                matrix=generator.confusion_matrix(y,pred,labels=generator.LABELS)
                extra={'F1_Macro_CV':measured['F1_Macro'],'F1_Macro_SD':0.,'Accuracy_CV':measured['Accuracy'],'F1_Weighted_CV':measured['F1_Weighted']}
            stats[task]={'modelo':tasks[task]['modelo'],'apps_evaluadas':len(y),'candidato':measured,
                'referencias':refs}
            rows.to_csv(self.final/f'predicciones_{task}.csv',index=False)
            pd.DataFrame([{'Modelo':tasks[task]['modelo'],**extra}]).to_csv(self.sel/f'comparacion_{task}.csv',index=False)
            pd.DataFrame({'variable':FEATURES_2026,'disminucion_score_media':[0.]*6,'desviacion':[0.]*6,**{f'repeticion_{i}':[0.]*6 for i in range(1,6)}}).to_csv(self.final/f'importancia_permutacion_{task}.csv',index=False)
        manifest={'estado':'seleccionado_sin_evaluar_holdout','perfil':prep['perfil'],'features':FEATURES_2026,
            'datos_preparados_sha256':data_sha,'fuentes_sha256':prep['fuentes_sha256'],
            'particion':{'desarrollo':dev,'holdout_reservado':test}}
        cv={'modo':'seleccion','folds_seleccion':5,'tareas':tasks}
        generator.guardar(manifest,self.sel/'ejecucion.json');generator.guardar(cv,self.sel/'metricas_seleccion.json')
        protocol={'ejecucion_sha256':generator.sha256(self.sel/'ejecucion.json'),
            'metricas_seleccion_sha256':generator.sha256(self.sel/'metricas_seleccion.json'),
            'datos_preparados_sha256':data_sha,'candidatos':tasks}
        final={'evaluacion':'holdout_interno_final','apps_reservadas':len(test),'protocolo_sha256':generator.huella(protocol),'tareas':stats}
        fm={'estado':'completado','particion':manifest['particion'],'protocolo_sha256':generator.huella(protocol),
            'candidatos_sha256':{t:v['artefacto_sha256'] for t,v in tasks.items()}}
        for name,obj in [('protocolo_aplicado.json',protocol),('evaluacion.json',fm),('metricas_finales.json',final)]:generator.guardar(obj,self.final/name)
        pd.DataFrame(matrix,index=generator.LABELS,columns=generator.LABELS).to_csv(self.final/'matriz_confusion.csv')
        database.Base.metadata.drop_all(self.engine);database.Base.metadata.create_all(self.engine)
        self.db=sessionmaker(bind=self.engine)();self.addCleanup(self.db.close)

    def payload(self): return generator.construir(self.prep,self.sel)

    def test_agregados_preservan_conteos_sin_exportar_identidades(self):
        with patch('joblib.load',side_effect=AssertionError('No cargar modelos')):
            data=self.payload()
        general=data['dataset']['perfiles'][0];self.assertEqual(general['apps'],120);self.assertEqual(general['ratings'],90)
        self.assertEqual(sum(general['popularidad']),120)
        self.assertEqual(sum(p['apps'] for p in data['dataset']['perfiles'][1:]),120)
        self.assertNotIn('paquete.app',json.dumps(data));self.assertNotIn('App sintética',json.dumps(data))
        self.assertIsNone(general['precio_mediano_pago'])

    def test_rechaza_cambio_de_datos_modelo_y_metricas(self):
        for path in [self.prep/'apps_preparadas.csv',self.sel/'regresion.joblib']:
            before=path.read_bytes();path.write_bytes(before+b' ')
            with self.subTest(path=path.name),self.assertRaises(ValueError):self.payload()
            path.write_bytes(before)
        path=self.final/'metricas_finales.json';obj=generator.leer(path);obj['tareas']['regresion']['candidato']['MAE']+=1
        generator.guardar(obj,path)
        with self.assertRaises(ValueError):self.payload()

    def test_rechaza_ids_duplicados_y_etiquetas_alteradas(self):
        path=self.final/'predicciones_clasificacion.csv';df=pd.read_csv(path);before=path.read_bytes()
        df.loc[0,'App_ID']=df.loc[1,'App_ID'];df.to_csv(path,index=False)
        with self.assertRaises(ValueError):self.payload()
        path.write_bytes(before);df=pd.read_csv(path);df.loc[0,'real']='INVENTADA';df.to_csv(path,index=False)
        with self.assertRaises(ValueError):self.payload()

    def render_panel(self,path,datafile):
        router=self.paneles.crear_router(self.main.templates)
        endpoint=next(r.endpoint for r in router.routes if getattr(r,'path',None)==path)
        with patch.object(self.paneles,'DATA_FILE',datafile):return endpoint(request(path),self.db)

    def test_paneles_renderizan_evidencias_separadas_y_estado_vacio(self):
        file=self.base/'paneles.json';generator.guardar(self.payload(),file)
        page=self.render_panel('/evaluacion',file).body.decode()
        for text in ['Reserva final 2026','Selección CV 2026','Histórico 2018','No es validación externa','Probabilidades']:
            self.assertIn(text,page)
        empty=self.render_panel('/datos',self.base/'ausente.json').body.decode()
        self.assertIn('aún no están preparados',empty)

    def test_json_en_html_escapa_contenido_activo(self):
        payload=self.payload();payload['dataset']['perfiles'][1]['categoria']='</script><script>alert(1)</script>'
        file=self.base/'paneles.json';generator.guardar(payload,file)
        page=self.render_panel('/datos',file).body.decode()
        self.assertNotIn('</script><script>alert(1)',page)
        self.assertIn('\\u003c/script\\u003e',page)

    def registro(self,user,name):
        return PredictionHistory(user_id=user,app_name=name,category='EDUCATION',genre='Education',
            content_rating='Everyone',app_type='Free',price=0,size_mb=35,min_android_ver=5,
            rating_pred=4.2,popularity_pred='Media',confidence=50,suggestions_json='[]')

    def test_panel_principal_y_historial_solo_muestran_propietario(self):
        users=[User(full_name='Uno',email='uno@test.pe',hashed_password='fixture'),User(full_name='Dos',email='dos@test.pe',hashed_password='fixture')]
        self.db.add_all(users);self.db.commit()
        self.db.add_all([self.registro(users[0].id,'APP_PROPIA'),self.registro(users[1].id,'APP_AJENA')]);self.db.commit()
        for path,endpoint in [('/',self.main.home),('/historial',self.main.ver_historial)]:
            page=asyncio.run(endpoint(request(path,users[0].id),self.db)).body.decode()
            self.assertIn('APP_PROPIA',page);self.assertNotIn('APP_AJENA',page)
        anonymous=asyncio.run(self.main.home(request(),self.db)).body.decode()
        self.assertNotIn('APP_PROPIA',anonymous);self.assertNotIn('APP_AJENA',anonymous)

    def test_formulario_y_prediccion_original_siguen_conectados(self):
        page=asyncio.run(self.main.formulario_analisis(request('/analizar'),self.db)).body.decode()
        for name in ['app_name','category','genre','content_rating','app_type','price','size_mb','min_android_ver']:
            self.assertIn(f'name="{name}"',page)
        with patch.object(self.main,'modelo_rating',LegacyRating()),patch.object(self.main,'modelo_popularidad',LegacyClassifier()):
            response=asyncio.run(self.main.procesar_prediccion(request('/predecir'),app_name='Prueba de integración',
                category='EDUCATION',genre='Education',content_rating='Everyone',app_type='Free',price=0.,
                size_mb=35.,min_android_ver=5.,db=self.db))
        self.assertIn('Prueba de integración',response.body.decode())
        self.assertEqual(self.db.query(PredictionHistory).count(),1)

    def test_login_y_registro_conservan_campos_y_acciones(self):
        page=asyncio.run(self.main.login_form(request('/login'))).body.decode()
        self.assertIn('auth-showcase',page)
        for action in ['/login','/registro']:self.assertIn(f'action="{action}"',page)
        for name in ['email','password','full_name']:self.assertIn(f'name="{name}"',page)
        self.assertNotIn('Acceso Demo',page)


if __name__=='__main__':unittest.main()
