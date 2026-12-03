from pyspark.sql import SparkSession
from pyspark.sql.functions import col, current_timestamp, lit, sum as spark_sum, to_date, trim
from pyspark.sql.types import StringType, StructField, StructType


spark = SparkSession.builder.appName("MedallionLayersDemo").getOrCreate()

# Raw source records are kept as strings in Bronze so the original values remain available.
raw_schema = StructType(
    [
        StructField("order_id", StringType(), True),
        StructField("customer_id", StringType(), True),
        StructField("order_date", StringType(), True),
        StructField("product", StringType(), True),
        StructField("quantity", StringType(), True),
        StructField("unit_price", StringType(), True),
    ]
)

raw_data = [
    ("1001", " C001 ", "2026-01-10", "Laptop", "1", "1200.00"),
    ("1002", "C002", "2026-01-10", "Mouse", "2", "25.50"),
    ("1003", "C001", "2026-01-11", "Keyboard", "1", "75.00"),
    ("1002", "C002", "2026-01-10", "Mouse", "2", "25.50"),  # Duplicate
    ("1004", "C003", "2026-01-11", "Monitor", "1", "250.00"),
    ("1005", "C004", "2026-01-12", "Webcam", "-1", "40.00"),  # Invalid quantity
]

bronze_df = (
    spark.createDataFrame(raw_data, schema=raw_schema)
    .withColumn("_source_file", lit("sample_orders.csv"))
    .withColumn("_ingested_at", current_timestamp())
)

# Silver: standardize values, apply proper types, remove duplicates, and reject invalid rows.
silver_df = (
    bronze_df.select(
        trim(col("order_id")).alias("order_id"),
        trim(col("customer_id")).alias("customer_id"),
        to_date(trim(col("order_date")), "yyyy-MM-dd").alias("order_date"),
        trim(col("product")).alias("product"),
        trim(col("quantity")).cast("int").alias("quantity"),
        trim(col("unit_price")).cast("decimal(10, 2)").alias("unit_price"),
    )
    .dropDuplicates(["order_id"])
    .filter(
        col("order_id").isNotNull()
        & col("customer_id").isNotNull()
        & col("order_date").isNotNull()
        & col("quantity").isNotNull()
        & col("unit_price").isNotNull()
        & (col("quantity") > 0)
        & (col("unit_price") >= 0)
    )
    .withColumn("line_total", col("quantity") * col("unit_price"))
)

# Gold: produce a daily sales summary for reporting.
gold_df = (
    silver_df.groupBy("order_date")
    .agg(
        spark_sum("quantity").alias("units_sold"),
        spark_sum("line_total").alias("revenue"),
    )
    .orderBy("order_date")
)

print("Bronze - raw records with ingestion metadata")
bronze_df.show(truncate=False)

print("Silver - cleaned and typed order lines")
silver_df.show(truncate=False)

print("Gold - daily sales summary")
gold_df.show(truncate=False)

spark.stop()