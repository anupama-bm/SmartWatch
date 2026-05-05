"""
Test configuration — ensures each test module uses its own database.
"""
import os
import asyncio
import pytest

def pytest_configure(config):
    """Set up DB path early, before any test modules are imported."""
    # Use separate DBs for the two test suites to avoid locking
    if hasattr(config, 'workerinput'):
        return  # pytest-xdist worker
    
    # Default DB for test_smartwatch.py
    if not os.getenv('DB_PATH'):
        os.environ['DB_PATH'] = 'data/test_smartwatch.db'
