// RUN: %jlc -Wall -Werror -O3 %s -o %t && %t

static volatile long long sink;

int
main(void)
{
  long long l = -10000;
  int count = 0;

  for (; l < 1390451930000LL; l *= -3)
  {
    sink = l;
    count++;
    l++;
  }

  if (count != 19)
    return 1;
  if (sink != -3873914324634LL)
    return 2;
  return 0;
}
