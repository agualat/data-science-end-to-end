# Semana 14, Sesión 1: Monitoreo en producción II: deriva de datos y deriva conceptual

> Objetivo de la sesión: distinguir deriva de datos de deriva conceptual en el modelo de tu proyecto, y diseñar una alerta que detecte cuál de las dos lo está degradando.

**Lectura previa de esta sesión:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 9: Continual Learning and Test in Production.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El Ejercicio 1 es un notebook (simula la deriva y elige el umbral); el Ejercicio 2, un script del servicio (la alerta queda ahí, corriendo con cada predicción).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la deriva de datos y qué es la deriva conceptual? Da un ejemplo de cada una.**

Deriva de datos: cambia la distribución de las entradas, P(X), y la relación con el objetivo sigue igual. Ejemplo: en una semana de feriado llegan muchos más viajes al aeropuerto. Deriva conceptual: cambia la relación entre las entradas y el objetivo, P(y|X), aunque las entradas sean las mismas. Ejemplo: la ciudad sube la tarifa por taxímetro, y el mismo viaje cuesta más.

**¿Por qué el artículo dice que hay que monitorear las dos, y no solo el desempeño del modelo?**

Porque el desempeño necesita la verdad, que llega tarde o no llega, y la deriva de datos se ve en el momento: avisa antes. Además, saber cuál de las dos está pasando dice qué hacer (no siempre es reentrenar), y una deriva de datos no siempre empeora el modelo, así que mirarla sola daría falsas alarmas.

## Pregunta de apertura

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

Cambió lo que se cobra por el mismo viaje: es deriva conceptual. La tabla de noviembre lo confirma: el error sube solo en los viajes con taxímetro, y los de tarifa fija siguen bien, como si hubiera subido la tarifa por taxímetro. Mirando solo los viajes que llegan no lo habría detectado, porque son iguales a los de octubre.

## Ejercicio 1: ¿deriva de datos o deriva conceptual?

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`ejercicio1_deriva.ipynb`](./starter/ejercicio1/ejercicio1_deriva.ipynb) entrena la versión 1 del modelo de la tarifa y simula semanas de 300 viajes: semanas normales, semanas de feriado con más viajes al aeropuerto (deriva de datos) y semanas con un aumento de la tarifa por taxímetro (deriva conceptual). Para cada una mide el PSI de dos features contra los viajes de entrenamiento y el MAE del modelo. Los 4 `TODO`: la fórmula del PSI, medir 200 semanas normales, y las dos derivas simuladas.

Corre todas las celdas antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1 y 2):** antes de medir las semanas normales, ¿qué PSI esperas para una semana en la que nada cambió? Después de medirlas: ¿cuál fue el máximo en 200 semanas?

Esperaba un PSI bajo pero no 0, porque 300 viajes al azar nunca reparten igual que la referencia. En 200 semanas normales, el promedio fue 0.050 en distancia y 0.035 en zona, y el máximo, 0.121 y 0.109.

**Respuesta 2 (TODO 3 y 4):** antes de correr, ¿qué esperas que pase con el PSI y con el MAE en la semana de feriado? ¿Y en la semana del aumento?

En el feriado esperaba que el PSI suba (más viajes desde y hacia el aeropuerto, más largos) y que el MAE casi no cambie. En el aumento, lo contrario: PSI como el de una semana normal y MAE mucho mayor. Así salió: feriado con peso 4, PSI 0.189 y 0.196 y MAE 0.97; aumento de 20%, PSI 0.077 y 0.062 y MAE 4.16.

**Respuesta 3 (Paso 4):** en la semana de feriado con peso 8, el PSI es más de diez veces el de una semana normal. ¿Empeoró el modelo? ¿Por qué?

No: el MAE bajó, de 1.19 a 0.94. Los viajes al aeropuerto tienen tarifa fija, que el modelo predice muy bien, y siguen siendo viajes que vio en el entrenamiento. Cambió qué viajes llegan, pero no la relación entre el viaje y la tarifa.

**Respuesta 4 (Paso 5):** ¿qué umbral de PSI elegirías para la alerta, y con qué dos números de la tabla lo justificas?

0.15: con ese umbral, 0% de falsas alarmas en las 200 semanas normales (cuyo máximo fue 0.121) y 97.5% de detección de los feriados con peso 4. Con 0.10 habría 4% de falsas alarmas, y con 0.20 la detección cae a 71.5%.

**Lo que mostró la simulación:**

| Escenario | PSI de distancia | PSI de zona | MAE |
|---|---|---|---|
| Semanas normales (máximo de 200) | 0.1214 | 0.1091 | 1.3164 |
| Feriado, aeropuerto ×4 (promedio de 10 semanas) | 0.2211 | 0.1965 | 1.0441 |
| Aumento de 20% (promedio de 10 semanas) | 0.0456 | 0.0426 | 4.0505 |

## Ejercicio 2: la alerta, en el servicio

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de la tarifa de la sesión pasada tiene ahora una ruta `/deriva`. [`deriva.py`](./starter/ejercicio2/deriva.py) trae `MonitorDeDeriva`: guarda los últimos 300 viajes que recibió el servicio y calcula el PSI de `distancia_km` y de `zona_origen` contra la referencia que guarda `entrenar.py` (`referencia_deriva.json`), con el umbral de 0.15. Los pasos 1 a 3 tienen `TODO` (las proporciones numéricas, las categóricas y el PSI); los pasos 4 (guardar solo los últimos viajes) y 5 (el estado, con la alerta) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`. Después:

```
python entrenar.py
python simular_semanas.py
```

[`simular_semanas.py`](./starter/ejercicio2/simular_semanas.py) manda al servicio una semana normal, una de feriado y una del aumento, y muestra `/deriva` después de cada una (no lo modifiques).

**Respuesta 1:** ¿qué dijo `/deriva` después de cada semana? ¿Alguna alerta te sorprendió, o te faltó?

Semana normal: PSI 0.053 en distancia y 0.055 en zona, sin alerta. Feriado: 0.258 y 0.221, con alerta. Aumento: 0.058 y 0.048, sin alerta. Ninguna me sorprendió; la que falta es la del aumento, que es justo la que este monitor no puede ver, porque los viajes no cambiaron.

**Respuesta 2:** la alerta del monitor no dijo nada en la semana del aumento, que es la que más empeora el modelo. ¿Qué alerta de la sesión pasada sí la habría visto, y por qué tarda más?

La del MAE semanal de `desempeno.py`, que une cada predicción con la tarifa cobrada. Tarda más porque necesita la verdad: la tarifa se conoce recién al terminar el viaje, y el MAE se resume por semana, así que hay que esperar a juntar suficientes viajes cobrados.

**Respuesta 3:** escribe la regla que usaría el equipo para decidir, con las dos alertas (la de deriva de este ejercicio y la del MAE de la sesión pasada), si lo que pasa es deriva de datos, deriva conceptual o nada. ¿Qué haría en cada caso?

PSI alto y MAE normal: deriva de datos que no daña. Se vigila, se revisa si algún segmento empeora, y no se reentrena de urgencia. PSI alto y MAE alto: deriva de datos que daña. Se reentrena con datos recientes que incluyan la nueva población. PSI normal y MAE alto: deriva conceptual. Se busca la causa (por ejemplo, un cambio de tarifa), se reentrena con viajes posteriores al cambio y, mientras tanto, se avisa a quien usa las tarifas. Los dos normales: nada.

**Si terminas antes:** el monitor mira solo dos features. Inventa una semana con deriva de datos que este monitor no vería. ¿Empeoraría el modelo?

Una semana de lluvia en que casi todos los viajes son a hora pico, con las mismas zonas y distancias de siempre: el monitor no mira la hora y no alertaría. Empeoraría poco mientras esas horas estén bien representadas en el entrenamiento, porque el modelo usa la hora; si el tráfico alarga los viajes más de lo que el modelo aprendió, los viajes con taxímetro se cobrarían más de lo estimado.

## Ejercicio 3: la deriva de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio instrumentado de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: la simulación, en `monitoreo/`

Un notebook o un script que, con tus datos de prueba:

- mida el PSI de al menos dos de tus features en ventanas normales (del tamaño de lo que recibe tu servicio en un período), para saber cuánto se mueve sin que nada cambie;
- simule una deriva de datos y una deriva conceptual que tengan sentido en tu problema, y mida el PSI y tu métrica de la Semana 11 en cada una;
- elija el umbral de la alerta con esos números, y guarde la referencia que necesita el servicio.

### Entregable 2: la alerta, en el servicio

Un monitor de deriva en tu servicio (puedes adaptar `deriva.py`) con una ruta que diga el PSI de la ventana actual y si hay alerta, y una prueba en `servicio/test_api.py` que compruebe que la alerta se enciende con una ventana alejada de la referencia.

### Entregable 3: `docs/monitoreo.md`

Agrega la sección **Deriva**: la tabla de la simulación, el umbral elegido y por qué, y qué deriva no detecta tu alerta.

**En tu proyecto, ¿qué deriva de datos es la más probable, y empeoraría tu modelo? ¿Y qué deriva conceptual?**

De datos: el envejecimiento de la flota. La edad crece con el calendario y en noviembre el 63 % de los discos ya superaba la edad máxima del entrenamiento; también los contadores acumulados (R_9 horas encendido, R_173 desgaste) y los huecos de cobertura de telemetría. Puede empeorar el modelo, porque los discos viejos quedan fuera de lo que vio al entrenar. Conceptual: un cambio de firmware, de carga de trabajo o de cómo se registra un reemplazo, que cambie qué telemetría anuncia una falla sin que las entradas cambien.

**Si tu alerta de deriva se enciende y tu métrica de desempeño no cambia, ¿qué haces?**

Reviso la fuente y la calidad de los datos antes de tocar el modelo: si es un hueco de cobertura o un contador que crece con el tiempo, se corrige o se marca como calidad de datos, sin reentrenar. Si la deriva es real, sigo vigilando el costo y el recall por evento en los prefijos maduros, porque el desempeño se conoce 30 días después y con menos de 20 eventos todavía no dice nada. En el proyecto, el PSI solo abre un diagnóstico de entradas y por sí solo no puede pedir reentrenamiento.

## Antes de la próxima sesión

**Lectura:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

En las últimas cuatro sesiones construiste un servicio, un registro, métricas y alertas, con PSI, MAE, p95 y recall. ¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

Al científico de datos le importan el método, la métrica y cómo se validó; a quien paga, qué decisión cambia y cuánto cuesta. Al científico de datos: "Desde el 16 de noviembre el MAE de la versión 1 se triplicó, solo en los viajes con taxímetro, sin deriva en las entradas: es deriva conceptual." A quien paga: "Desde el 16 de noviembre, casi la mitad de los pasajeros paga 20% más de lo que le estimamos, y necesitamos actualizar el modelo para corregirlo."
