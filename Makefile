IMAGE ?= yubi-p4

.PHONY: run
run:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)
