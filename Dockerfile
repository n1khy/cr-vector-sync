FROM node:20-alpine
WORKDIR /app
COPY --chown=node:node package*.json ./
RUN npm ci --ignore-scripts || npm install --ignore-scripts
COPY --chown=node:node . .
USER node
CMD ["npm", "test"]
