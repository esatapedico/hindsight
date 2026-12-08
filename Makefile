destroy-all-snowflakes:
	@scripts/compose-snowflakes.sh $(if $(APPLY),--apply,)

.PHONY: destroy-all-snowflakes
