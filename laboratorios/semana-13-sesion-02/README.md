# Semana 13, Sesión 2: Monitoreo en producción I: métricas de rendimiento

> Objetivo de la sesión: definir las métricas de monitoreo del modelo de tu proyecto en producción, distinguiendo métricas de sistema (latencia, disponibilidad) de métricas de modelo (desempeño).

**Lectura previa de esta sesión:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 8: Data Distribution Shifts and Monitoring.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los laboratorios de hoy son scripts. El Ejercicio 1 no necesita levantar uvicorn: `simular_noviembre.py` le manda las peticiones al servicio con `TestClient`, como las pruebas.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿por qué no alcanza con vigilar la salud y el volumen de peticiones del servicio? ¿Qué hay que medir además?**

Porque la salud y el volumen dicen que el servicio responde, no que responde bien: un modelo puede devolver predicciones cada vez peores con código 200 y en pocos milisegundos. Además de las métricas de sistema hay que medir el desempeño del modelo contra la verdad, la calidad de los datos que entran y la deriva de las entradas y de las predicciones.

**El artículo dice que la verdad (ground truth) a veces llega con demora, o no llega. ¿Qué propone medir mientras tanto?**

Medidas indirectas que se conocen en el momento: la distribución de las entradas (deriva de datos), la distribución de las predicciones (por ejemplo, qué fracción se marca como positiva), y la calidad de los datos. No prueban que el modelo empeoró, pero avisan antes de que llegue la verdad.

## Pregunta de apertura

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?

Nada de lo que ya mido lo delata: la latencia, `/salud` y la versión siguen bien mientras las tarifas se alejan de lo cobrado. Solo me enteraría comparando cada predicción con la tarifa que se cobró, y para eso hay que guardar cada predicción con un identificador que permita unirla después con la verdad.

## Ejercicio 1: la tarifa, instrumentada

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa con la versión 1 del modelo (la red de 64 neuronas), ahora con dos agregados. Un middleware (una función que corre alrededor de cada petición) mide cuánto tarda cada predicción y con qué código responde; `/metricas` resume esas mediciones. Y cada predicción queda guardada en `predicciones.jsonl`, con un identificador que la app guarda junto al viaje. [`simular_noviembre.py`](./starter/ejercicio1/simular_noviembre.py) manda al servicio los 1156 viajes de noviembre y escribe `cobros.csv`, lo que el sistema de cobros anotó al terminar cada viaje: el identificador de la predicción y la tarifa cobrada (no lo modifiques). [`desempeno.py`](./starter/ejercicio1/desempeno.py) une las dos cosas y calcula el error por semana. Los 4 `TODO`: medir la latencia, resumir las métricas, guardar cada predicción y calcular el error por semana.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
python simular_noviembre.py
python desempeno.py
pytest -v
```

**Respuesta 1 (antes de los TODO):** los 1156 viajes recibieron su tarifa. ¿Qué dicen `/metricas` y `desempeno.py`? ¿Qué podrías afirmar sobre el servicio en noviembre?

`/metricas` devolvía `{}` y `desempeno.py` terminaba con "No hay predicciones.jsonl". Solo podía afirmar que el servicio respondió a los 1156 viajes; nada sobre su latencia, sus errores ni si las tarifas fueron buenas.

**Respuesta 2 (TODO 1 y 2):** antes de correr la simulación, ¿qué latencia p95 esperas, y cuántos errores de validación? ¿Esperas que la latencia cambie entre la primera y la última semana del mes?

Esperaba una p95 de pocos milisegundos (un modelo chico, sin red de por medio) y 3 errores de validación, las tres peticiones mal formadas de la simulación. No esperaba que la latencia cambie entre semanas: lo que cuesta predecir no depende de la fecha. Salió p50 de 1.82 ms y p95 de 2.0 ms, con 3 errores de validación y 0 de servidor.

**Respuesta 3 (TODO 3):** el servicio devuelve `id_prediccion` y lo guarda en el registro. ¿Para qué lo necesita el sistema de cobros? ¿Qué pasaría si solo se guardaran la fecha y la tarifa estimada?

Para anotar la tarifa cobrada junto a la predicción exacta que la originó, y así unirlas sin ambigüedad. Con solo la fecha y la tarifa estimada no hay una llave confiable: hay varios viajes en el mismo minuto, y faltarían la versión y la entrada, así que no se podría calcular el error de cada viaje ni separarlo por versión.

**Respuesta 4 (TODO 4):** el MAE en prueba de la versión 1 fue 1.17. Antes de correr `desempeno.py`, ¿qué esperas para cada semana de noviembre?

Esperaba un MAE cercano a 1.17 en todas las semanas, quizás algo más por ser datos nuevos. Las dos primeras semanas salieron así (1.18 y 1.34), pero desde el 16 de noviembre el MAE saltó a 4.29 y 4.30, casi cuatro veces el de prueba.

**Lo que mostró el monitoreo:**

Latencia p50 1.82 ms y p95 2.0 ms; 3 errores de validación y 0 de servidor en 1159 peticiones. MAE por semana: 2/11, 1.18 (1.01 veces la referencia); 9/11, 1.34 (1.15); 16/11, 4.29 (3.67); 23/11, 4.30 (3.68).

## Ejercicio 2: el fraude, cuando la verdad tarda tres semanas

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de fraude guardó los 5874 pagos que evaluó en noviembre en [`predicciones_fraude.csv`](./starter/ejercicio2/predicciones_fraude.csv): la probabilidad, si mandó el pago a revisión y cuánto tardó. Un fraude se confirma cuando el titular de la tarjeta reclama el cobro, entre 2 y 21 días después; los confirmados están en [`contracargos.csv`](./starter/ejercicio2/contracargos.csv). Hoy es 14 de diciembre. [`monitoreo_fraude.py`](./starter/ejercicio2/monitoreo_fraude.py) arma el reporte del mes. Los pasos 1 a 3 tienen `TODO`: la latencia p95 por día, la tasa de alertas por semana y los fraudes confirmados hasta hoy. Los pasos 4 (el recall de las semanas cuyos fraudes ya se confirmaron) y 5 (las alertas) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python monitoreo_fraude.py`.

**Respuesta 1:** el reporte da tres tipos de alerta. ¿Cuáles son de sistema y cuáles de modelo? ¿El día de la latencia alta coincide con alguna semana de recall bajo?

De sistema, la latencia p95 (78.2 ms el 10 de noviembre). De modelo, la tasa de alertas (indirecta) y el recall. El 10/11 cae en la semana del 9, cuyo recall (0.736) es normal: no coinciden. La caída del recall empieza la semana del 16, con la latencia normal: son dos problemas distintos.

**Respuesta 2:** la tasa de alertas se puede calcular el mismo día; el recall, tres semanas después. ¿Qué semana mostró primero el problema la tasa de alertas, y cuándo lo confirmó el recall? ¿Por qué la tasa de alertas no alcanza para decir que el modelo empeoró?

La tasa de alertas lo mostró la semana del 16 de noviembre (0.050 contra 0.0758 de referencia), visible ya en esa misma semana. El recall lo confirmó cuando la semana maduró: domingo 22 más 21 días, el 13 de diciembre (0.276 contra 0.661). La tasa de alertas no alcanza porque puede bajar sin que el modelo empeore, por ejemplo si llegan menos pagos riesgosos o hay menos fraude; no dice cuántos de los pagos que dejó pasar eran fraude.

**Respuesta 3:** ¿por qué el reporte no muestra el recall de la semana del 23 de noviembre, si ya hay fraudes confirmados de esa semana?

Porque todavía no está madura: termina el domingo 29 y sus fraudes pueden confirmarse hasta el 20 de diciembre. Hoy, 14 de diciembre, faltan contracargos por llegar, y un recall con fraudes incompletos sería engañoso.

**Si terminas antes:** cambia `HOY` a `"2026-11-30"` y vuelve a correr. ¿Qué semanas tienen recall? ¿Desde qué día el reporte puede mostrar la caída del recall de la semana del 16?

Al 30 de noviembre solo la semana del 2 tiene recall (0.767), y las alertas de modelo son solo las indirectas. La caída del recall de la semana del 16 se puede mostrar desde el 13 de diciembre.

## Ejercicio 3: el monitoreo de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio de las dos sesiones anteriores. Esta vez no hay plantilla.

### Entregable 1: el servicio, instrumentado

- Un middleware que mida la latencia y el código de cada predicción, y una ruta `/metricas` con, al menos, la cantidad de peticiones, los errores de validación, los errores de servidor y la latencia p50 y p95.
- Cada predicción queda en un registro (un archivo JSONL en `monitoreo/`, por ejemplo) con su identificador, el momento, la versión del modelo, la entrada y la salida. Lo que haga falta para unirla después con la verdad tiene que estar en ese registro.
- Pruebas en `servicio/test_api.py` que comprueben que una predicción queda registrada y que `/metricas` separa los errores de validación de los de servidor, con un registro temporal (`tmp_path`).

### Entregable 2: `monitoreo/desempeno.py`

Une el registro con la verdad de tu proyecto y calcula la métrica de la Semana 11 por período (día o semana) y por versión. Si en tu proyecto la verdad no llega, o llega muy tarde, define una métrica que se pueda calcular antes y explica qué te dice y qué no.

### Entregable 3: `docs/monitoreo.md`

Una tabla con cada métrica que vigilas: si es de sistema o de modelo, de dónde sale, cuándo se conoce y con qué umbral alerta.

**¿Cuánto tarda en llegar la verdad en tu proyecto, y qué métrica te avisa mientras tanto?**

30 días: el target dice si el SSD falla en los 30 días siguientes, así que la predicción de hoy se juzga dentro de un mes, y los lotes simulados liberan sus targets a fin del lote más 30 días. Mientras tanto avisan la calidad de las entradas, el PSI (sobre todo el PSI residual de la edad, el único calibrado) y la tasa de alertas comparada con el presupuesto de CV de 2,55 alertas por 1.000 SSD-mes.

**¿Qué falla de tu modelo no vería ninguna de tus métricas de sistema?**

Que deje pasar las fallas. La API puede responder 200 en milisegundos con un score para cada disco mientras el recall por evento baja; de hecho, en noviembre fue de 4,24 %. Tampoco verían que las alertas se concentren en los discos viejos y dejen sin ticket a los jóvenes.

## Antes de la próxima sesión

**Lectura:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe el servicio son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

Si los viajes son los mismos, cambió la relación entre el viaje y la tarifa: lo que se cobra por el mismo viaje (por ejemplo, un aumento de la tarifa por taxímetro). Es deriva conceptual. Mirando solo los viajes que llegan no lo habría detectado: solo se ve al comparar la tarifa estimada con la cobrada.
