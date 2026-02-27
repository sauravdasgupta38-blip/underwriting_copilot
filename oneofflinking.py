import os
import sys
from dotenv import load_dotenv

# 1. Ensure the Microsoft sample client file is in your local directory
try:
    from content_understanding_client import AzureContentUnderstandingClient
except ImportError:
    print("❌ Error: 'content_understanding_client.py' not found.")
    print("Please copy it from the Azure sample repository into this folder.")
    sys.exit(1)

# 2. Load environment variables from .env
load_dotenv()

AZURE_AI_ENDPOINT = os.getenv("AZURE_AI_ENDPOINT")
AZURE_AI_API_KEY = os.getenv("AZURE_AI_API_KEY")
API_VERSION = "2025-11-01" #

GPT_4_1 = os.getenv("GPT_4_1_DEPLOYMENT")
GPT_4_1_MINI = os.getenv("GPT_4_1_MINI_DEPLOYMENT")
TEXT_EMBEDDING = os.getenv("TEXT_EMBEDDING_3_LARGE_DEPLOYMENT")

# 3. Initialize the Client
try:
    client = AzureContentUnderstandingClient(
        endpoint=AZURE_AI_ENDPOINT,
        api_version=API_VERSION,
        subscription_key=AZURE_AI_API_KEY
    )
    print(f"✅ Connected to Azure AI Content Understanding at: {AZURE_AI_ENDPOINT}")
except Exception as e:
    print(f"❌ Failed to connect: {e}")
    sys.exit(1)

# 4. Link the Models
print("📋 Linking model deployments...")
try:
    # Update defaults to map model names to your deployments
    result = client.update_defaults({
        "gpt-4.1": GPT_4_1,
        "gpt-4.1-mini": GPT_4_1_MINI,
        "text-embedding-3-large": TEXT_EMBEDDING
    })
    
    print("✅ Default model deployments configured successfully!")
    print("   Model mappings:")
    for model, deployment in result.get("modelDeployments", {}).items():
        print(f"     {model} → {deployment}")

    print("\n🎉 You are done! You only ever needed to run this once.")

except Exception as e:
    print(f"❌ Failed to configure defaults: {e}")