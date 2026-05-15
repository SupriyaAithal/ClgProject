from flask import Blueprint, render_template, request, redirect, url_for, flash, session, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
import json
import os
from datetime import datetime,timezone
import logging


logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Define the blueprint
auth_bp = Blueprint('auth_bp', __name__)

# Path to the JSON file for storing users
USER_FILE = '../logs/users.json'
SESSION_LOG_FILE = 'logs/session_logs.json'

# Helper function to load users from the JSON file
def load_users():
    if os.path.exists(USER_FILE):
        with open(USER_FILE, 'r') as file:
            return json.load(file)
    return {}

# Helper function to save users to the JSON file
def save_users(users):
    with open(USER_FILE, 'w') as file:
        json.dump(users, file, indent=4)

import json
from datetime import datetime

def log_session_duration(user, session_start, session_end, duration):
    """ Log session duration to a JSON file. """
    log_data = {
        "user": user,
        "session_start": session_start.isoformat(),  # Convert to ISO format for JSON serialization
        "session_end": session_end.isoformat(),  # Convert to ISO format for JSON serialization
        "duration": str(duration)  # Convert timedelta to string
    }

    # Append the log entry to a JSON file
    
    # Try to load existing logs or create an empty list if file doesn't exist
    try:
        with open(SESSION_LOG_FILE, 'r') as f:
            logs = json.load(f)
    except FileNotFoundError:
        logs = []

    # Add the new log entry
    logs.append(log_data)
    
    # Write the updated logs back to the file
    with open(SESSION_LOG_FILE, 'w') as f:
        json.dump(logs, f, indent=4)  # Write the log with indentation for readability


# Registration route
@auth_bp.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        data = request.get_json()  # Read JSON data from the request
        username = data.get('username')
        password = data.get('password')

        # Load the existing users
        users = load_users()

        # Check if the username already exists
        if username in users:
            # flash('Username already exists!')
            # return redirect(url_for('auth_bp.register'))
            return jsonify({"success": False, "message": "Username already exists!"}), 400

        # Hash the password and store the user
        users[username] = generate_password_hash(password)
        save_users(users)
        # flash('Registration successful! Please login.')
        # return redirect(url_for('auth_bp.login'))
        return jsonify({"success": True, "message": "Registration successful! Please login."}), 201
    
    # return render_template('register.html')

# Login route
@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        data = request.get_json()  # Read JSON data from the request
        if not data:
            return jsonify({"success": False, "message": "Invalid request. No JSON received."}), 400

        username = data.get('username')
        password = data.get('password')

        # Load the users from the JSON file
        users = load_users()

        # logger.debug(f"Username: {username}, Password: {password}")
        # logger.debug(f"Loaded users: {users}")

        # Check if the user exists and the password is correct
        if username in users and check_password_hash(users[username], password):
             # Store the username and session start time
            session.clear() 
            session['username'] = username
            session['logged_in'] = True
            session['start_time'] = datetime.now(timezone.utc)  # Store the session start time

            # flash('Login successful!')
            return jsonify({
                 "success": True,
                 "message": "Login successful!",
                 "user": {"username": username}
            }), 200

    else:
            return jsonify({"success": False, "message": "Invalid username or password"}), 401

    # return render_template('login.html')

# Logout route
@auth_bp.route('/logout')
def logout():
    if 'logged_in' in session:
        # Get session start time and calculate session duration
        session_start = session.get('start_time')
        session_end = datetime.now(timezone.utc)
        
        if session_start:
            session_duration = session_end - session_start

            # Log the session duration
            log_session_duration(
                user=session.get('username', 'Unknown'),
                session_start=session_start,
                session_end=session_end,
                duration=session_duration
            )

        # Clear the session
        session.clear()
    # return redirect(url_for('auth_bp.login'))
    return jsonify({"success": True, "message": "Logged out successfully"}), 200
