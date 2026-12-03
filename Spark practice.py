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
    ("1006", "C002", "2026-01-12", "USB-C Hub", "1", "45.00"),
    ("1007", "C005", "2026-01-12", "Laptop", "2", "1150.00"),
    ("1008", "C003", "2026-01-13", "Keyboard", "2", "70.00"),
    ("1009", "C001", "2026-01-13", "Monitor", "1", "275.00"),
    ("1010", "C006", "2026-01-14", "Mouse", "3", "24.99"),
    ("1011", "C004", "2026-01-14", "Webcam", "2", "39.50"),
    ("1012", "C005", "2026-01-15", "USB-C Hub", "2", "42.00"),
    ("1013", "C002", "2026-01-15", "Laptop", "1", "1199.99"),
    ("1014", "C006", "2026-01-16", "Keyboard", "1", "72.50"),
    ("1015", "C003", "2026-01-16", "Mouse", "2", "25.00"),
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