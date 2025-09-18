#!/usr/bin/env python3

import os
import claude_llm_sdk as claude

def main():
    print("=== Testing with Current Model Names ===\n")
    
    # Load environment
    claude.load_env_file()
    
    # Test available models
    print("Available models:")
    models = claude.get_available_models()
    for i, model in enumerate(models[:5]):  # Show first 5
        print(f"  {i+1}. {model}")
    print(f"  ... and {len(models)-5} more\n")
    
    # Create connection with current model
    print("Creating connection with Claude Sonnet 4...")
    try:
        # Create config with the current model
        config = claude.ClaudeConfig(
            model="claude-sonnet-4-20250514",  # Current model
            max_tokens=1000,
            temperature=0.7
        )
        
        connection = claude.ClaudeConnection(config)
        print(f"✅ Connection created: {connection}")
        
        # Test opening connection
        print("\nTesting connection...")
        success = connection.open()
        print(f"✅ Connection opened: {success}")
        
        # Test a simple message
        print("\nSending test message...")
        response = connection.send_message("Hello! Please respond with exactly: 'Hello back from Claude Sonnet 4!'")
        print(f"✅ Response received:")
        print(f"   Content: {response.content}")
        print(f"   Model: {response.model}")
        print(f"   Stop reason: {response.stop_reason}")
        if response.usage:
            print(f"   Usage: {response.usage}")
            
        print(f"\n✅ Connection status: {connection}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        
        # Try with an alias model
        print(f"\nTrying with alias model 'claude-sonnet-4-0'...")
        try:
            config = claude.ClaudeConfig(model="claude-sonnet-4-0")
            connection = claude.ClaudeConnection(config)
            connection.open()
            response = connection.send_message("Hello from alias model test!")
            print(f"✅ Alias model works: {response.content[:50]}...")
        except Exception as e2:
            print(f"❌ Alias model also failed: {e2}")
            
            # Try Claude 3.5 Haiku as fallback
            print(f"\nTrying fallback model 'claude-3-5-haiku-20241022'...")
            try:
                config = claude.ClaudeConfig(model="claude-3-5-haiku-20241022")
                connection = claude.ClaudeConnection(config)
                connection.open()
                response = connection.send_message("Hello from Haiku!")
                print(f"✅ Haiku model works: {response.content[:50]}...")
            except Exception as e3:
                print(f"❌ All models failed: {e3}")

if __name__ == "__main__":
    main()
