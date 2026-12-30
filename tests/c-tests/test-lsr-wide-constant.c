// RUN: %jlc -Wall -Werror -O3 %s -o %t && %t

#include <limits.h>

static volatile int sink;
static int calls;

static void
g(int value)
{
  sink = value;
  calls++;
}

int
main(void)
{
  int m = 4;
  int i = m;
  do
  {
    g(i * INT_MAX / 2);
  } while (--i > 0);

  if (calls != 4)
    return 1;
  if (sink != INT_MAX / 2)
    return 2;
  return 0;
}
