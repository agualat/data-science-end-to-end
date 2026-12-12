# Semana 14, Sesión 2: Comunicación técnica y ejecutiva de los resultados

> Objetivo de la sesión: adaptar la presentación de los resultados y limitaciones de tu proyecto a una audiencia técnica y a una audiencia ejecutiva.

**Lectura previa de esta sesión:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Hoy se escribe más de lo que se programa: los dos scripts preparan los números y los gráficos, y el trabajo es decidir qué se dice a quién.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué hay que saber de la audiencia antes de preparar la presentación? ¿Qué recomienda hacer con la jerga técnica?**

Quiénes son, qué decisiones toman, cuánto saben del tema y qué les importa (costos, riesgos, objetivos), para elegir qué contar y en qué unidad. Recomienda evitar la jerga técnica con audiencias no técnicas, o traducirla a términos del negocio y ejemplos concretos.

**¿Qué lugar le da el artículo a las limitaciones y a la incertidumbre de los resultados?**

Un lugar explícito: hay que decirlas con claridad, no esconderlas, junto con los supuestos y la incertidumbre (rangos, qué no hace el modelo), porque eso da confianza y permite decidir sabiendo el riesgo.

## Pregunta de apertura

¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

Para un científico de datos: "Desde el 16 de noviembre el MAE de la versión 1 subió de 1.18 a 4.3 dólares, solo en los viajes con taxímetro y sin deriva en las entradas: es deriva conceptual."

Para quien paga: "Desde el 16 de noviembre, casi la mitad de los pasajeros paga 20% más de lo que le estimamos, y podemos corregirlo actualizando el modelo."

## Ejercicio 1: noviembre, para dos audiencias

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) tiene los 1156 viajes de noviembre del monitoreo de la Semana 13: la tarifa estimada por la versión 1, la cobrada y si el viaje tenía tarifa fija. [`graficos_tarifa.py`](./starter/ejercicio1/graficos_tarifa.py) calcula el resumen por semana y dibuja dos gráficos con los mismos datos, `grafico_tecnico.png` y `grafico_ejecutivo.png`. Los 3 `TODO`: el resumen, el gráfico técnico y el gráfico ejecutivo.

```
python graficos_tarifa.py
```

**Respuesta 1 (TODO 1):** el MAE pasó de 1.18 a 4.29. Antes de calcularlo: ¿qué número de la tabla le dirías a la gerente de operaciones, que nunca oyó hablar del MAE?

El porcentaje de pasajeros que pagaron más de 20% sobre lo que les estimamos: 3% y 6% las dos primeras semanas, 47% y 46% las dos últimas. O, si quiere dólares, que cada pasajero paga en promedio 4.2 dólares más de lo estimado (antes, unos centavos).

**Respuesta 2 (TODO 2 y 3):** los dos gráficos usan los mismos viajes. Haz una lista de todo lo que cambia entre uno y otro: la métrica, el título, la cantidad de series, los colores.

Cambia la métrica (MAE en dólares contra porcentaje de pasajeros que pagan 20% más); el título (describe lo que se mide contra dice la conclusión); la cantidad de series (dos, taxímetro y tarifa fija, más la línea del MAE de prueba, contra una sola); los colores (uno por serie contra gris para lo normal y rojo para las dos semanas del problema); la leyenda (está en el técnico, no hace falta en el ejecutivo); los valores escritos encima de las barras (solo en el ejecutivo); los nombres de los ejes (unidad técnica contra lenguaje llano); y el marco, más limpio en el ejecutivo.

**Respuesta 3:** escribe las dos diapositivas. Cada una tiene un título que es una oración completa, el gráfico y como máximo cuatro líneas.

**Diapositiva técnica** (para el equipo de datos):

**Desde el 16/11 el MAE de la versión 1 se triplicó, y solo en los viajes con taxímetro**

- Se midió el MAE semanal uniendo las 1156 predicciones de noviembre con la tarifa cobrada, separado por tipo de tarifa.
- Taxímetro: de 1.3 a 4.7 dólares; tarifa fija, estable cerca de 0.3. El PSI de las entradas no se movió.
- Conclusión: deriva conceptual (el mismo viaje se cobra más), no de datos; hay que reentrenar con viajes posteriores al 16/11.
- Limitación: solo dos semanas después del cambio, y la causa (un aumento de la tarifa por taxímetro) se infiere de los datos, no está confirmada.

**Diapositiva ejecutiva** (para la gerente de operaciones):

**Desde el 16 de noviembre, casi la mitad de los pasajeros paga 20% más de lo que le estimamos**

- Qué pasó: el precio de los viajes con taxímetro subió, y nuestro estimado sigue calculando con los precios de antes.
- Qué cuesta: cada pasajero paga en promedio 4.2 dólares más de lo que le prometimos, y eso trae reclamos y desconfianza.
- Qué recomendamos: actualizar el estimado con los viajes de las últimas semanas; los viajes de tarifa fija no necesitan cambios.
- Qué necesitamos: su aprobación, y que operaciones nos avise de los cambios de tarifa antes de que entren en vigor.

## Ejercicio 2: el fraude, en dólares

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El reporte técnico de la Semana 13 decía que el recall de la semana del 16 cayó de 0.74 a 0.28. [`costos_fraude.py`](./starter/ejercicio2/costos_fraude.py) lo traduce a dólares con los costos de la Semana 11 (40 por fraude no detectado, 3 por revisar un pago legítimo). Los pasos 1 a 3 tienen `TODO`: los errores por semana, su costo y el costo de una semana normal. Los pasos 4 (la oración para la gerencia) y 5 (lo que cuesta un mes así) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python costos_fraude.py`.

**Respuesta 1:** ¿qué oración te dio el paso 4? ¿Qué le falta para que la gerente pueda decidir algo?

"La semana del 2026-11-16, el fraude que no detectamos y las revisiones costaron 2359 dolares, 2.7 veces una semana normal." Le falta todo lo que permite decidir: la causa, qué recomendamos, qué le pedimos y qué pasa si no hace nada (un mes así cuesta unos 5968 dólares más que uno normal).

**Respuesta 2:** escribe el mensaje ejecutivo completo, en cinco oraciones como máximo: qué pasó, cuánto cuesta, qué recomiendan, qué necesitan y qué riesgo queda.

La semana del 16 de noviembre, el fraude que no detectamos y las revisiones nos costaron 2359 dólares, 2.7 veces una semana normal (867). Si no hacemos nada, un mes así cuesta unos 6000 dólares más que uno normal. Recomendamos reentrenar el modelo de fraude con los pagos recientes y, mientras tanto, revisar más pagos. Necesitamos su aprobación para aumentar las revisiones manuales durante las próximas semanas. El riesgo que queda: los fraudes se confirman hasta tres semanas después, así que la semana del 23 podría estar costando lo mismo y todavía no lo sabemos.

**Respuesta 3:** el costo de 40 dólares por fraude no detectado es una suposición de la Semana 11. ¿Dónde lo dirías, en el mensaje ejecutivo o en el técnico? ¿Qué pasa con tu recomendación si el costo real fuera la mitad?

En el técnico, con el detalle del cálculo; en el ejecutivo, como mucho una nota de que el costo es estimado. Si el costo fuera de 20 dólares, la semana del 16 costaría 1259 dólares contra 507 de una semana normal, 2.5 veces, y un mes así unos 3000 dólares más en vez de 6000. La recomendación de reentrenar se mantiene, porque la semana sigue costando más del doble; lo que se debilita es aumentar las revisiones manuales, que cuestan 3 dólares cada una y compensan menos.

## Ejercicio 3: los resultados de tu proyecto, dos veces

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable 1: `docs/resultados_tecnico.pdf`

Una diapositiva para otra persona del equipo de datos: el modelo y la línea base, la métrica de la Semana 11 con su esquema de validación, lo que mostró el monitoreo y las limitaciones, con los números.

### Entregable 2: `docs/resultados_ejecutivo.pdf`

La misma diapositiva para quien decide si se usa el modelo: un título que dice la conclusión, el resultado en la unidad de quien decide (dinero, tiempo, casos), qué recomiendan, qué necesitan y qué no hace el modelo. Sin el nombre del algoritmo ni de la métrica.

Puedes armar las dos diapositivas en lo que prefieras (Google Slides, PowerPoint, Markdown exportado) y guardarlas en PDF.

**¿Qué número de tu proyecto usaste en la versión ejecutiva que no aparece en la técnica? ¿De dónde salió?**

Ninguno nuevo: los mismos números de la técnica, traducidos. El recall de 4,24 % pasó a "anticipa 4 de cada 100 fallas", la precisión de 11,86 % a "12 de cada 100 alertas terminan en falla", y k=20 a "una falla no anticipada cuesta 20 veces una revisión inútil". Salen de la prueba completa de noviembre de 2019 (notebook 08 y `docs/evidencia/etica_y_negocio.md` del PSet 4).

**¿Qué limitación dejaste en las dos versiones, y cómo la dijiste en cada una?**

Que el sistema anticipa muy pocas fallas. En la técnica, como "recall por evento 4,24 %" junto a los costos supuestos y las features sin calibrar; en la ejecutiva, como "anticipa 4 de cada 100 fallas" en el título y "no detecta la mayoría de las fallas ni reemplaza el monitoreo actual".

## Antes de la próxima sesión

**Lectura:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

Hoy escribiste "qué no hace el modelo" en una diapositiva. Ahora imagina que sí lo hace mal: ¿bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse?

Si durante dos prefijos maduros seguidos, con al menos 20 eventos cada uno y con el modelo ya reentrenado, cuesta más que la regla de respaldo R_198, o si falta la edad del disco en más de 5 % de las filas durante dos lotes. Lo activa SRE con `FORCE_FALLBACK`, y se enteran el equipo de datos, operaciones de almacenamiento y quien consume los tickets.
