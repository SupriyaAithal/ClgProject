#!/usr/bin/env python3
"""
Script to register documents from existing completed workflows.
This populates the document management system with documents from past workflows.
"""

import requests
import json

def register_existing_documents():
    """Register all documents from completed workflows."""
    
    # URL for the registration endpoint
    url = 'http://127.0.0.1:5002/api/documents/register-existing'
    
    print("Registering documents from existing workflows...")
    print(f"Calling: {url}")
    
    try:
        # Make POST request to register existing workflows
        response = requests.post(url)
        
        if response.status_code == 200:
            result = response.json()
            print("\n✅ SUCCESS!")
            print(f"Status: {result.get('status')}")
            print(f"Message: {result.get('message')}")
            print(f"Workflows processed: {result.get('total_workflows_processed', 0)}")
            print(f"Documents registered: {result.get('total_documents_registered', 0)}")
            
            if result.get('errors'):
                print(f"\n⚠️  Errors encountered: {len(result['errors'])}")
                for error in result['errors']:
                    print(f"  - {error}")
        else:
            print(f"\n❌ ERROR: HTTP {response.status_code}")
            print(f"Response: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("\n❌ ERROR: Could not connect to the server.")
        print("Please make sure the Flask server is running at http://127.0.0.1:5002")
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")

if __name__ == '__main__':
    register_existing_documents()

