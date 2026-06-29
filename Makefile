CC     = gcc
CFLAGS = -std=c11 -O2 -Wall
TARGET = toolkit
SRC    = src/main.c src/linear_algebra.c src/calculus.c src/activation.c src/regression.c

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRC) -lm
	@echo "Build successful. Run: ./toolkit"

clean:
	rm -f $(TARGET)
