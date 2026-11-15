# Start from a lightweight image containing Python 3.12.
FROM python:3.12-slim

# Prevent Python from writing .pyc bytecode files.
ENV PYTHONDONTWRITEBYTECODE=1

# Send Python output straight to the container logs without buffering it.
ENV PYTHONUNBUFFERED=1

# Set /app as the working directory for subsequent instructions and commands.
WORKDIR /app

# Copy the dependency list from the project into /app in the image.
COPY requirements.txt ./

# Install the listed Python dependencies without keeping pip's download cache.
RUN python -m pip install --no-cache-dir -r requirements.txt

# Copy the project's package configuration into /app.
COPY pyproject.toml ./

# Copy the research assistant's Python source code into the image.
COPY src/research_assistant/ ./src/research_assistant/

# Install the project itself. --no-deps avoids reinstalling its dependencies,
# which were installed from requirements.txt above.
RUN python -m pip install --no-cache-dir --no-deps .

# Copy the trained router into the image and give user and group 10001 ownership.
COPY --chown=10001:10001 artifacts/router.joblib ./artifacts/router.joblib

# Run the container as user 10001 and group 10001, rather than as root.
USER 10001:10001

# When the container starts, run the prediction module.
ENTRYPOINT ["python", "-m", "research_assistant.predict"]