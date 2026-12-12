# Semana 15, Sesión 1: Ética operativa y criterios de retirada de modelos

> Objetivo de la sesión: argumentar bajo qué criterios operativos y éticos el modelo de tu proyecto, u otro caso real discutido en clase, debería ajustarse o retirarse de producción.

**Lectura previa de esta sesión:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los dos ejercicios usan los datos de noviembre de la Semana 13: los viajes con la tarifa estimada y la cobrada, y los pagos con sus contracargos.

## Antes de empezar

A partir de la lectura previa:

**¿En qué fases divide el artículo la vida de un modelo? ¿Qué dice sobre cuándo hay que retirarlo y qué hay que hacer al retirarlo?**

En diseño y desarrollo, validación, despliegue, monitoreo y mantenimiento, y retiro. Un modelo se retira cuando queda obsoleto (su desempeño ya no alcanza o hay uno mejor que lo reemplaza) o cuando deja de cumplir una norma. Al retirarlo hay que planear la transición al reemplazo, avisar a quienes dependen de él, quitar sus dependencias y archivar el modelo, sus datos y su documentación, para poder auditar después las decisiones que tomó.

**El artículo dice que un modelo se retira cuando queda obsoleto o deja de cumplir una norma. ¿Alcanza eso para decidir, un lunes cualquiera, si el modelo de tu proyecto se apaga?**

No. "Obsoleto" y "deja de cumplir una norma" son razones, no reglas que se puedan aplicar un lunes. Para decidir hace falta escribirlas antes: qué métrica, con qué umbral, durante cuántos períodos seguidos, en qué grupos, quién decide, quién se entera y qué reemplaza al modelo mientras tanto.

## Pregunta de apertura

La sesión pasada te pregunté bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse. Escribe tu respuesta de entonces, o la de hoy si cambió.

La misma: se apaga si cuesta más que la regla R_198 durante dos prefijos maduros seguidos (≥20 eventos, con el modelo reentrenado en servicio), o si falta la edad en más de 5 % de las filas durante dos lotes. Lo que agregué hoy: decirlo con la métrica, el umbral y los períodos de `etica.yml`, y que SRE es quien conmuta, mientras el equipo de datos, operaciones de almacenamiento y quien consume los tickets se enteran.

## Ejercicio 1: el criterio de la tarifa, en código

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) son los mismos 1156 viajes de la sesión pasada. [`criterio_retirada.py`](./starter/ejercicio1/criterio_retirada.py) aplica, semana por semana, un criterio escrito en las constantes del principio: cuándo se reentrena el modelo, cuándo se apaga y qué zonas hay que revisar. Los 4 `TODO`: el ajuste, el retiro, las zonas y la decisión.

```
python criterio_retirada.py
```

**Respuesta 1 (TODO 1 y 2):** el 47% de los pasajeros pagó más de 20% sobre lo estimado en la semana del 16 de noviembre. ¿Apagarías el modelo esa misma semana, o esperarías a la siguiente? ¿Qué pierdes en cada caso?

Esperaría a la siguiente, como dice el criterio: una sola semana mala puede ser ruido, y apagar el modelo deja a los pasajeros sin estimado. Lo que pierdo esperando: otra semana en que casi la mitad de los pasajeros (46% de 239 viajes, unos 110) paga más de 20% sobre lo estimado. Lo que pierdo apagando esa misma semana: el estimado de todos los viajes, también el de los de tarifa fija, que seguían bien, y el riesgo de apagar por una semana rara. La semana del 16 ya dispara `ajustar`, así que el reentrenamiento empieza sin esperar.

**Respuesta 2 (TODO 3):** antes del aumento del 16 de noviembre, el modelo parecía funcionar: solo 4.4% de los pasajeros pagaba más de 20% sobre lo estimado. ¿Crees que eso vale igual para todas las zonas de origen? ¿Cuál esperas que esté peor, y por qué?

No: un 4.4% del total puede esconder zonas mucho peores. Esperaba que estuviera peor una zona con pocos viajes en el entrenamiento, donde el modelo aprendió menos. Salió Harlem: 10.3% de sus pasajeros pagó más de 20% sobre lo estimado, más del doble del total, con 39 viajes.

**Respuesta 3 (TODO 4):** la tabla final dice `ajustar` en la semana del 16 y `retirar` en la del 23. ¿Qué tiene que pasar el día que el script dice `retirar`? ¿Qué ve el pasajero en la app a partir de ese momento?

Ese día el servicio deja de usar el modelo y pasa a la alternativa acordada (la línea base o una regla simple con la tarifa del taxímetro), se avisa a producto, operaciones y atención al cliente, se registra la decisión con los números que la dispararon, y el modelo no vuelve hasta que una versión reentrenada con viajes posteriores al 16 de noviembre pase la validación. El pasajero deja de ver el estimado del modelo: ve el de la regla de respaldo, o un rango con el aviso de que la tarifa final la marca el taxímetro.

## Ejercicio 2: el criterio del fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Los pagos de noviembre de la Semana 13, con un archivo nuevo, [`tarjetas.csv`](./starter/ejercicio2/tarjetas.csv), que dice si cada tarjeta es nacional o extranjera. Hoy es 14 de diciembre. [`criterio_fraude.py`](./starter/ejercicio2/criterio_fraude.py) tiene los mismos pasos del Ejercicio 1, con el recall en vez del MAE, el costo semanal de la Semana 14 en vez de los pasajeros que pagan de más, y el origen de la tarjeta en vez de la zona. Los pasos 1 a 3 tienen `TODO`. Los pasos 4 (la decisión) y 5 (nuevo: las semanas que todavía no se pueden juzgar) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python criterio_fraude.py`.

**Respuesta 1:** ¿qué decisión te dio la semana del 23 de noviembre? ¿Por qué el script no la juzga todavía, si su recall ya está calculado?

`esperar`. Su recall (0.394) y su costo (1717 dólares) están calculados con los contracargos que llegaron hasta hoy, pero la semana todavía no es madura: sus fraudes se pueden confirmar hasta el 20 de diciembre. Con fraudes que faltan, el recall y el costo no son los definitivos, y juzgarla ahora sería decidir con números que van a cambiar.

**Respuesta 2:** ¿qué origen de tarjeta te salió para revisar? Ponlo en la unidad de quien paga: de cada 100 compras legítimas de ese grupo, ¿a cuántas el sistema las manda a revisión? ¿Y en el total?

Las tarjetas extranjeras. De cada 100 compras legítimas con tarjeta extranjera, el sistema manda unas 10 a revisión (9.8%, con 244 pagos); en el total, unas 3.5 de cada 100 (con tarjeta nacional, 2.9). A un cliente extranjero lo frenan tres veces más que a uno nacional sin haber hecho nada.

**Respuesta 3:** ese grupo aparece en las semanas en que el modelo funcionaba bien: el recall era 0.77 y 0.74. ¿Ajustar, retirar o seguir igual? ¿Quién tendría que decidirlo, y qué necesita saber?

Ajustar, no retirar: el modelo en total funcionaba, pero le traslada el costo de sus errores a un grupo. Lo ajustaría revisando el umbral o las features que pesan sobre las tarjetas extranjeras, y midiendo cuántos fraudes reales hay en ese grupo. Lo tendrían que decidir el responsable de riesgo y el de negocio, con cumplimiento o legal, porque puede ser un trato desigual por nacionalidad. Necesitan saber cuánto cuesta una falsa alarma para un extranjero (un pago bloqueado lejos de su banco), cuántos fraudes evita el modelo en ese grupo y cuánto costaría el ajuste.

**Si terminas antes:** cambia `HOY` a `"2026-12-21"` y corre de nuevo. ¿Qué cambia en la semana del 23, y por qué una semana de espera cambió la decisión?

Al 21 de diciembre la semana del 23 ya es madura: llegaron más contracargos (de 66 a 82 fraudes), el recall queda en 0.402 y el costo sube a 2056 dólares, por encima del doble de una semana normal (1734). Con la semana del 16 también sobre ese umbral, son dos semanas seguidas y la decisión pasa a `retirar`. Una semana de espera no cambió el modelo: completó los fraudes, y con ellos el costo real.

## Ejercicio 3: el criterio de retirada de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable: `docs/criterio_retirada.md`

- **Qué reemplaza al modelo** si se apaga: la línea base de tu PSet 3, una regla o el proceso de antes, y qué pierde quien usa las predicciones mientras tanto.
- **Las condiciones**, cada una con su respuesta (revisar, ajustar o retirar), una métrica que tu monitoreo ya registra (la de desempeño, la de deriva o una de sistema), el umbral, cuántos períodos seguidos tiene que cumplirse y por qué ese número.
- **Al menos una condición por grupo:** el grupo de tus datos donde un error del modelo cae sobre alguien distinto (una zona, un tipo de cliente, un producto), con su métrica desagregada y el mínimo de casos para juzgarlo. Si en tu proyecto ninguno aplica, explica por qué.
- **Qué riesgo justifica cada condición:** operativo (lo que cuesta un error) o ético (a quién perjudica y si puede reclamar).
- **Quién decide y quién se entera** en cada respuesta, y qué tiene que cumplir una versión nueva para volver a producción.
- **Lo que tu criterio no ve:** una situación en que el modelo empeora sin que ninguna condición se cumpla.

**¿Qué condición de tu criterio se hubiera cumplido ya, con los datos de tu monitoreo de las Semanas 13 y 14?**

La de deriva de la edad: en el lote 5 alterado el PSI residual fue 0,685, sobre el umbral de 0,25, y pide revisar. El recall de noviembre, 4,24 %, está bajo el 5 % de la condición de recall, y en la cohorte de 2.048 SSD el modelo costó 1,87 más que no actuar, pero ninguna de las dos se cumple formalmente: los prefijos tuvieron 8 a 10 eventos, menos que los 20 exigidos, y no hay tres prefijos seguidos.

**¿En qué grupo de tus datos el error del modelo perjudica más, y por qué ese y no otro?**

En los discos jóvenes (hasta 221 días y de 222 a 468). En la muestra de 32 SSD, el modelo alertó solo en los de más de 468 días, así que una falla temprana queda sin ticket, y la interrupción la sufren los usuarios de esos discos, que no saben que existe el modelo y no pueden reclamarle. Lo elijo antes que otros grupos porque la edad es la feature que más deriva con el tiempo y la que el proyecto ya audita por grupo, pero con 1, 1 y 14 eventos todavía no se puede afirmar la diferencia.

## Antes de la próxima sesión

**Sin lectura nueva.** La próxima sesión es el Laboratorio Integrador II: el recorrido de las Semanas 8 a 15 (warehouse en DuckDB, entrenamiento, registro, predicción por lotes, monitoreo y criterio de retirada) en un solo proyecto, sobre reservas de hotel. Llega con MLflow respondiendo en tu Codespace (`bash .devcontainer/mlflow-server.sh` desde la raíz si no responde). El PSet 4 vence ese día.
