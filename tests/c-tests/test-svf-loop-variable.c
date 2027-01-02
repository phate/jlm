// RUN: %jlc -J=AAAndersenRegionAware -J=StoreValueForwarding -J=DeadNodeElimination %s -o %t && %t

static int data[] = { ' ', '\t', 'A' };
static int pos;

__attribute__((noinline)) static int
next_char(void)
{
  return data[pos++];
}

__attribute__((noinline)) static int
skip_white_space(int c)
{
  for (;;)
  {
    switch (c)
    {
    case '/':
      c = next_char();
      break;
    case '\n':
      pos++;
    case '\t':
    case ' ':
      c = next_char();
      break;
    default:
      return c;
    }
  }
}

int
main(void)
{
  return skip_white_space(next_char()) == 'A' ? 0 : 1;
}
