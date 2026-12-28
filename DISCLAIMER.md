# Disclaimer

**blama is alpha software. Don't use it in production, or for anything where a wrong answer or a crash would hurt somebody or cost you something.**

- **No warranty.** blama is provided as it is, without a warranty of any kind, stated or implied. You run it at your own risk. Its authors aren't liable for damage or loss that comes from using it, as far as the law allows.
- **Everything may change.** Options, file layouts and the API can change or go away from one commit to the next. There are no stable releases yet.
- **The language is young too.** blama is written in [Blood](https://github.com/anomalyco/blood), which calls itself early pre-alpha. Its compiler may have bugs that end up in blama, its ownership checker has [known gaps](https://github.com/anomalyco/blood/blob/HEAD/.github/SECURITY.md), and its next version may not compile this code.
- **Keep the server to yourself.** `--serve` listens on this computer only and asks for no key unless you give it one with `--api-key`. Don't pass its port on to a network or to the internet. Nobody has audited blama's security.
- **It drives your graphics card directly.** blama writes its own programs for the card. A bad one can make the driver restart or bring the computer down, so save your work before the first start.
- **Models make things up.** What a model writes can be wrong, harmful or offensive, and a tool call it makes can be a bad idea. Check both before you act on them.
- **Models have their own terms.** No model comes with blama. Whoever made the one you use says what you may do with it.
- **Measurements are examples.** Speeds were measured on one computer, often once. Yours will differ.
- **Not affiliated.** blama isn't made or endorsed by the makers of Blood, llama.cpp, Muse Glimmer or CUDA. Their names belong to them.
