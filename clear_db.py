import firebase_admin
from firebase_admin import credentials, firestore

# Initialize Firebase using your existing JSON key
cred = credentials.Certificate("firebase_credentials.json")
firebase_admin.initialize_app(cred)
db = firestore.client()

# Get the collection
collection_ref = db.collection("investment_book_chunks")
docs = collection_ref.stream()

# Delete each document
deleted_count = 0
for doc in docs:
    doc.reference.delete()
    deleted_count += 1

print(f"Successfully deleted {deleted_count} documents from the database!")
