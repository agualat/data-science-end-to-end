# Semana 13, Sesión 1: Despliegue en producción: versionado y registro de modelos

> Objetivo de la sesión: versionar y registrar el modelo desplegado de tu proyecto, explicando qué problema resuelve un registro de modelos frente a sobrescribir el mismo archivo cada vez que se reentrena.

**Lectura previa de esta sesión:** ["What Is Model Governance?"](https://www.ibm.com/think/topics/model-governance), IBM.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 10: Infrastructure and Tooling for MLOps.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El registro de modelos es parte del mismo servidor de MLflow que usas desde la Semana 11: se levanta solo al iniciar el Codespace, en el puerto 5050 (si no responde, `bash .devcontainer/mlflow-server.sh`). Los scripts lo encuentran por la variable `MLFLOW_TRACKING_URI`. Los laboratorios de hoy son scripts.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la gobernanza de modelos, y qué componentes la forman?**

Es el conjunto de procesos y controles para gestionar los modelos durante todo su ciclo de vida, de forma trazable y auditable. La forman: un inventario o registro central de modelos, el versionado y el linaje (con qué datos, código y parámetros salió cada versión), la validación y aprobación antes de pasar a producción, el control de acceso, la documentación, el monitoreo en producción y la auditoría o cumplimiento normativo.

**El artículo pide un inventario central de modelos. ¿Qué datos tendría que tener ese inventario sobre cada modelo, y para qué los necesita alguien que no lo entrenó?**

Por cada modelo: nombre y propósito, dueño o responsable, versiones con su fecha, la corrida que produjo cada una (datos, código, parámetros), sus métricas de validación, cuál está en producción y desde cuándo, sus dependencias y sus limitaciones conocidas. Alguien que no lo entrenó lo necesita para reproducirlo, auditarlo, responder un reclamo (qué versión decidió qué), saber a quién preguntar y volver a una versión anterior sin adivinar.

## Pregunta de apertura

La sesión pasada, tu servicio cargaba `modelo.joblib`. Si la semana que viene reentrenas y vuelves a exportar, el archivo se reemplaza. Si mañana un usuario reclama por una predicción de hoy, ¿cómo sabrías qué modelo la produjo? ¿Y cómo volverías al modelo anterior si el nuevo resulta peor?

Con un solo archivo que se reemplaza no lo sabría: el modelo de hoy desaparece al exportar el nuevo, y la predicción no dice qué modelo la calculó. Hace falta un registro que guarde cada versión sin reemplazar las anteriores, y que cada predicción diga su versión. Para volver atrás, en vez de buscar un archivo viejo, se mueve un puntero (el alias de producción) a la versión anterior y se reinicia el servicio.

## Ejercicio 1: la tarifa, con registro

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa de la sesión pasada, ahora con el modelo en el registro de MLflow en vez de un archivo. [`registrar_modelo.py`](./starter/ejercicio1/registrar_modelo.py) entrena la red neuronal con el número de neuronas que le pases y la registra como una versión nueva del modelo `tarifa-taxis`. [`promover.py`](./starter/ejercicio1/promover.py) pone el alias `produccion` en la versión que le pases. [`versiones.py`](./starter/ejercicio1/versiones.py) lista las versiones con su error y sus alias (no lo modifiques). [`servicio.py`](./starter/ejercicio1/servicio.py) carga la versión que tiene el alias `produccion`. Los 4 `TODO`: registrar, promover, cargar desde el registro y responder qué versión calculó cada tarifa.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python registrar_modelo.py 64
python versiones.py
python promover.py 1
pytest -v
```

**Respuesta 1 (antes de los TODO):** `registrar_modelo.py` dice `Version None`, `versiones.py` no imprime nada y `promover.py` termina con un error. ¿Qué dice el error, y qué te dice sobre lo que hay en el registro?

`promover.py` termina con una `MlflowException` `RESOURCE_DOES_NOT_EXIST`: el modelo registrado `tarifa-taxis` no existe. Las corridas sí se guardaron, pero ningún modelo quedó en el registro: sin el `TODO 1`, el modelo nunca se registra, por eso la versión es `None` y `versiones.py` no tiene nada que listar.

**Respuesta 2 (TODO 1):** registra dos versiones, una con 64 neuronas y otra con 8. Antes de correr `versiones.py`, ¿cuántas versiones esperas ver, y qué pasó con la primera cuando registraste la segunda?

Esperaba dos versiones nuevas, y salieron dos. Mi registro ya tenía tres versiones de pruebas anteriores (redes de 100 neuronas), así que quedaron como la versión 4 (64 neuronas, MAE 1.1695) y la versión 5 (8 neuronas, MAE 1.1877), las dos sin alias. La primera no cambió: registrar la segunda crea un número nuevo y no reemplaza a ninguna.

**Respuesta 3 (TODO 2 y 3):** pon `produccion` en la versión 2 y levanta el servicio (`uvicorn servicio:app --port 8000`). ¿Qué versión dice `/salud`? Ahora mueve el alias a la versión 1 sin reiniciar uvicorn: ¿qué versión responde el servicio? ¿Y después de reiniciarlo?

En mi registro, la red de 8 neuronas es la versión 5 y la de 64, la 4. Con `produccion` en la 5, `/salud` dice `version_modelo: "5"`. Al mover el alias a la 4 sin reiniciar, el servicio sigue respondiendo con la 5 (69.98 dólares): lee el alias una sola vez, al arrancar, y se queda con el modelo que cargó. Después de reiniciarlo responde la versión 4 (70.07 dólares).

**Respuesta 4 (TODO 4):** las pruebas usan un modelo de prueba y una versión inventada, `"7"`, sin servidor de MLflow. ¿Qué prueba falla antes del `TODO 4`, y qué comprueba que el `/salud` no comprobaba?

Falla `test_cada_prediccion_dice_que_version_la_calculo`, porque la respuesta de `/predecir` no traía `version_modelo`. `/salud` dice qué versión está cargada en este momento; la prueba comprueba que cada tarifa queda ligada a la versión que la calculó, que es lo que sirve para un reclamo de una predicción vieja, cuando el alias ya puede apuntar a otra versión.

**Lo que respondió el servicio:**

Viaje de Midtown a JFK Airport (26.4 km, 2 pasajeros, tarjeta, 5/11 a las 08:30): con la red de 8 neuronas (versión 5 en mi registro), 69.98 dólares y `version_modelo: "5"`; con la de 64 (versión 4, después de reiniciar), 70.07 dólares y `version_modelo: "4"`.

## Ejercicio 2: el ciclo de vida del modelo de fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El equipo de fraude entrena modelos candidatos cada tanto, y quiere una regla: una versión llega a `produccion` solo si detecta más fraudes (mayor recall al umbral de 0.10) que la que está ahí. [`ciclo_fraude.py`](./starter/ejercicio2/ciclo_fraude.py) entrena tres candidatos, registra cada uno y decide si lo promueve. Los pasos 1 a 3 tienen `TODO`: registrar una versión con sus métricas, leer la métrica de una versión y averiguar qué versión está en producción. Los pasos 4 (decidir y mover el alias) y 5 (etiquetar la versión con el resultado) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python ciclo_fraude.py`.

**Respuesta 1:** ¿qué versión quedó en producción, y por qué no la última que se registró?

Quedó el gradient boosting (recall 0.661), que en mi registro es la versión 4: las versiones 1 y 2 son de dos corridas que fallaron antes de corregir el tipo de la versión. La última, la 5 (logística muy regularizada), tuvo recall 0.102, menor que el de la 4, y la regla solo promueve una versión si detecta más fraudes que la que está en producción, no por ser la más nueva.

**Respuesta 2:** la regresión logística muy regularizada tiene la mayor precisión de las tres. ¿Por qué la regla la rechazó? ¿Qué tendría que cambiar en la regla si la empresa decide que las falsas alarmas cuestan más que los fraudes no detectados?

Porque la regla solo compara el recall: con precisión 0.667 acierta casi siempre que alerta, pero alerta tan poco que solo detecta el 10% de los fraudes (recall 0.102 contra 0.661). Si las falsas alarmas cuestan más, la regla debería comparar el costo esperado de cada versión (costo de un fraude no detectado por los no detectados, más el costo de una revisión por las falsas alarmas), o exigir una precisión mínima además del recall, en vez de mirar una sola métrica.

**Respuesta 3:** abre el modelo `fraude-pagos` en la interfaz de MLflow (puerto 5050, pestaña **Models**). Si dentro de un mes alguien pregunta por qué la versión 3 nunca llegó a producción, ¿dónde está la respuesta?

En la propia versión rechazada (la 5 en mi registro): sus etiquetas dicen `validacion: rechazada` y `comparada_con: 4`, y su corrida guarda las métricas (recall 0.102 contra 0.661 de la versión 4). No hace falta que nadie lo recuerde.

**Si terminas antes:** vuelve a correr `python ciclo_fraude.py`. ¿Cuántas versiones hay ahora, y cuál está en producción? ¿Es lo que esperabas?

Hay 8 versiones (6 de las dos corridas completas) y producción sigue en la 4. Las nuevas 6, 7 y 8 son los mismos tres modelos (semilla fija): la 6 (0.644) y la 8 (0.102) pierden, y la 7 empata con la 4 en 0.661, y la regla pide un recall estrictamente mayor. Es lo esperado, aunque muestra que el registro acumula versiones idénticas: cada corrida registra aunque no cambie nada.

## Ejercicio 3: el registro de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio que construiste la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: el modelo, en el registro

- `servicio/registrar_modelo.py`: entrena tu modelo final, guarda su métrica principal en la corrida y lo registra como una versión nueva de un modelo con el nombre de tu proyecto. Cada vez que lo corres crea una versión; ninguna reemplaza a otra.
- `servicio/promover.py`: pone el alias `produccion` en la versión que le pases.
- Al menos dos versiones registradas (por ejemplo, con dos valores de un hiperparámetro), y una de ellas con el alias `produccion`.

Corre los scripts desde `psets/proyecto/` como módulos (`python -m servicio.registrar_modelo`), para que encuentren `modelado/`.

### Entregable 2: el servicio sabe qué versión sirve

- El script que exportaba el modelo (Semana 12) ahora exporta la versión con el alias `produccion`, y guarda su número junto al modelo (por ejemplo, en `servicio/modelo_version.txt`). La imagen lleva los dos archivos adentro: el contenedor no necesita llegar al servidor de MLflow.
- `/salud` y cada predicción responden `version_modelo`.
- Una prueba en `servicio/test_api.py` que compruebe que la predicción incluye la versión, con un modelo de prueba y una versión inventada.

### Entregable 3: `docs/despliegue.md`

Agrega la sección **Versionado y registro**: cómo se llama tu modelo en el registro, qué versión está en producción y con qué métrica, con qué criterio se mueve el alias, y los pasos para volver a la versión anterior.

**¿Con qué criterio decides que una versión nueva de tu modelo pasa a producción? ¿Quién lo decide en tu proyecto, y dónde queda registrada la decisión?**

Pasa a `champion` solo si, en la misma ventana madura y con k=20 fijado antes, su costo por 1.000 SSD-mes mejora al del champion en más que la desviación pareada del costo entre los cuatro pliegues de la CV, con el mismo contrato de 419 features y el mismo presupuesto de alertas. Lo propone el equipo de datos y lo firma SRE en la pausa de dictamen del flujo de Kestra. Queda en `decision.json` del ciclo, en las etiquetas de la versión en MLflow y en el diario del coordinador. El reentrenamiento del 7 de diciembre (v7) mejoró 9,10 con un margen de 64,48, así que el champion siguió en v5.

**Si tu servicio corre en un contenedor sin acceso al servidor de MLflow, ¿cómo sabe qué versión está sirviendo?**

Por el artefacto que carga: en CI y sin red usa el fixture exportado en `tests/fixtures/`, que guarda su versión y su run de procedencia, y cada respuesta, `/modelo` y `/salud` los devuelven. Si el registro no responde al arrancar, no inventa predicciones: responde 503. Si cae después, sigue con la versión en memoria y marca `recarga_fallida`.

## Antes de la próxima sesión

**Lectura:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?

Nada de lo que ya mido lo delata: la latencia, `/salud` y la versión siguen bien mientras las tarifas se alejan de lo cobrado. Solo me enteraría comparando cada predicción con la tarifa que se cobró, y para eso hay que guardar cada predicción con un identificador que permita unirla después con la verdad.
