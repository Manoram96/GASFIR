#!/usr/bin/env zsh

# Optional: If running this script from a cron job or a totally fresh shell, 
# you may need to explicitly initialize conda. Uncomment and adjust the path if needed:
# source ~/anaconda3/etc/profile.d/conda.sh
conda activate base

# Hardcoded absolute path to Anaconda Jupyter
J_BIN="/home/manoram/anaconda3/bin/jupyter"
LOG_DIR="jupyter_logs"
LOG_DIR="jupyter_logs"
mkdir -p "$LOG_DIR"

# Define servers as an associative array: [server_name]=port_number
typeset -A servers
servers=(
    [si]=8081
    [diamond]=8082
    [sio2]=8083
    [argon]=8084
    [helium]=8085
)

echo "Booting Jupyter servers..."

# Loop through the associative array (keys and values)
for name port in ${(kv)servers}; do
    # Check if the port is already in use to prevent silent failures
    if lsof -Pi :$port -sTCP:LISTEN -t >/dev/null ; then
        echo "⚠️  Port $port is already in use. Skipping $name."
        continue
    fi

    echo "Starting $name on port $port..."
    nohup bash -c "exec -a jupyter-$name env PATH=\"$PATH\" PYTHONPATH=\"$PYTHONPATH\" $J_BIN notebook --no-browser --port=$port" > "$LOG_DIR/${name}.log" 2>&1 &
done

echo "\n✅ All servers launched in the background!"
echo "Run the command below to get your VS Code connection URLs:"
echo "grep -E 'http://.*\\?token=' $LOG_DIR/*.log"