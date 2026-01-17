#!/usr/bin/env python3
"""
Setup script for RAG + Tree of Thoughts system.
Installs dependencies and initializes the system.
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(cmd, description):
    """Run a shell command and handle errors."""
    print(f"\n[{description}]")
    try:
        result = subprocess.run(cmd, shell=True, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error: {e}")
        return False


def main():
    """Run setup steps."""
    print("=" * 60)
    print("RAG + Tree of Thoughts - Setup")
    print("=" * 60)
    
    # Get absolute path to project directory
    project_dir = Path(__file__).parent.absolute()
    os.chdir(project_dir)
    
    # Step 1: Check Python version
    print("\n[Checking Python version]")
    python_version = sys.version_info
    if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 8):
        print("Error: Python 3.8+ required")
        sys.exit(1)
    print(f"✓ Python {python_version.major}.{python_version.minor}")
    
    # Step 2: Install dependencies
    if not run_command(
        f"{sys.executable} -m pip install -r requirements.txt",
        "Installing dependencies"
    ):
        print("Failed to install dependencies")
        return False
    print("✓ Dependencies installed")
    
    # Step 3: Verify directories
    print("\n[Verifying directory structure]")
    data_dir = project_dir / "data"
    docs_dir = data_dir / "documents"
    
    docs_dir.mkdir(parents=True, exist_ok=True)
    print(f"✓ Created {docs_dir}")
    
    # Step 4: Check for sample documents
    print("\n[Checking sample documents]")
    doc_files = list(docs_dir.glob("*.txt"))
    if doc_files:
        print(f"✓ Found {len(doc_files)} sample documents")
    else:
        print("⚠ No documents found. Please add .txt files to data/documents/")
    
    # Step 5: Configuration check
    print("\n[Configuration check]")
    print("✓ Review config.py and set:")
    print("  - OPENAI_API_KEY environment variable")
    print("  - Model name (config.llm.model_name)")
    print("  - Other parameters as needed")
    
    print("\n" + "=" * 60)
    print("Setup complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Set your OpenAI API key: export OPENAI_API_KEY='your-key'")
    print("2. Add documents to data/documents/ directory")
    print("3. Run: python main.py")
    print("\nFor help: python main.py --help")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
