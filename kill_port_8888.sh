#!/bin/bash

# Kill process running on port 8888

PORT=8888

# Find the PID of the process using the port
PID=$(lsof -t -i:$PORT 2>/dev/null)

if [ -z "$PID" ]; then
    echo "No process found running on port $PORT"
    exit 0
fi

echo "Found process $PID running on port $PORT"
kill -9 $PID

if [ $? -eq 0 ]; then
    echo "Successfully killed process $PID"
else
    echo "Failed to kill process $PID"
    exit 1
fi
