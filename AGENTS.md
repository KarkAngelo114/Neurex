## NeurexJS - a deep learning framework in NodeJS
This project has been brought to life because of my (the author) curiosity of how neural networks works under the hood. This project has started during my summer break before 1st sem on my 4th year college last year 2025. Earlier versions and initial published ones are available on my repository and also on NPM. This project has undergone several major/minor changes and refactor and now currently stabilizing and finalizing the APIs (public and internal APIs) so that few to zero breaking changes will happen on next release and publish.

## To AI Agents
Please follow this rules to avoid breaking the codebase.

* If you need to write code, ensure that it is clean, readable and maintainable. 
* Ensure variable names makes sense.
* Validate the code you think of first before implementing.
* If possible, add small comments so that the maintainers can understand what does the code you wrote do.
* Keep things modular.
* The entire project is CommonJS. Do not convert or use ES module syntax on internal modules.
* Public APIs are structured and grouped in namespaces based on their usage (see `index.js` of this root project directory). There's also `index.mjs` to support users whose project type is ESM. Importing public API modules requires only you to export the namespace.
* You can write test scripts but ensure they're inside the `tests` folder.
* For testing, use `jest`. If not yet installed as a dev dependency, you can install it.
* After testing, record all logs in a `.txt` file of what you found, the problem and recommended fixes for us maintainers to review. Use the `jest-reporter.js` in `test` folder for automated test report generator on an excel file.
* Organize test files in a folder based on test suite name.
* And of course, DO NOT PUSH code to any branches.
* DO NOT PUBLISH on NPM. The lead maintainer has the only right to publish.
* Use `git diff` and/or related github commands (if possible) to have context about changes.

## Project folder structure

```
neurex/
    |_ applications/
        |_ datasets/
        |_ models/
        |_ templates/
        |_ visualizers/
    |_ color-code/
    |_ core/
        |_ bindings/
            |_ float32Ops/
            |_ prebuilds/
        |_ exporters/
            |_ onnx/
    |_ err_flags/
    |_ gpu/
        |_ kernels/
    |_ layers/
        |_ layer_functions/
            |_ residual/
    |_ loss_functions/
    |_ metrics/
    |_ normalizers/
    |_ optimzers/
    |_ preprocessors/
    |_ schedulers/
    |_ tests/
    |_ utils/
```
