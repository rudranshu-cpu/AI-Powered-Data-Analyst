
from database.connection import test_database_connection

try:
    version = test_database_connection()

    print("Database connected successfully!")
    print("MySQL Version:", version)

except Exception as e:
    print("Database connection failed!")
    print("Error:", e)
