.PHONY: test build docker-build docker-up

test:
	npm test

build:
	npm run build --if-present

docker-build:
	docker build -t $(notdir $(CURDIR)):latest .

docker-up:
	docker compose up --build
